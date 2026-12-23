"""Source with the angular distribution of an IES LM-63 file.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

import optiland.backend as be
from optiland.nonsequential._utils import as_detached_param
from optiland.nonsequential.components.base import _get_transform
from optiland.nonsequential.ray_bundle import NSQRayBundle
from optiland.nonsequential.rng import EventSlot
from optiland.nonsequential.sources.base import BaseNSQSource, Spectrum
from optiland.nonsequential.units import lumens_to_watts

if TYPE_CHECKING:
    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential.ies_format import IESPhotometry
    from optiland.nonsequential.materials.nsq_material import NSQMaterial
    from optiland.nonsequential.rng import NSQRng

EmitterShape = Literal["point", "disk", "rect"]

_MAX_INVERSION_STEPS = 100


def _cell_integral(
    start: np.ndarray, value: np.ndarray, slope: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    """Integrate ``(value + slope * (x - start)) * sin(x)`` from start to theta."""
    d = theta - start
    cos_drop = 2.0 * np.sin(0.5 * (start + theta)) * np.sin(0.5 * d)
    return value * cos_drop + slope * (
        np.sin(theta) - np.sin(start) - d * np.cos(theta)
    )


@dataclass(frozen=True)
class IntensityTable:
    """A directional distribution that is bilinear in both angles.

    It covers part of the sphere around local +z and is zero elsewhere. The
    cumulative tables make it possible to sample it without error.

    Attributes:
        theta: Polar angles from local +z [rad], increasing, shape (n_t,).
        phi: Azimuths from local +x towards +y [rad], 0 to 2 pi, shape (n_p,).
        intensity: Intensity per unit of total flux [1/sr], shape (n_t, n_p).
        theta_cdf: Fraction of the flux below each polar angle, shape (n_t,).
        phi_integral: Integral of the intensity over azimuth, from 0 to each
            azimuth, shape (n_t, n_p).
    """

    theta: np.ndarray
    phi: np.ndarray
    intensity: np.ndarray
    theta_cdf: np.ndarray
    phi_integral: np.ndarray

    @classmethod
    def build(
        cls, theta: np.ndarray, phi: np.ndarray, intensity: np.ndarray
    ) -> tuple[IntensityTable, float]:
        """Tabulate a distribution.

        Args:
            theta: Polar angles [rad].
            phi: Azimuths [rad], from 0 to 2 pi.
            intensity: Intensity in any unit X, shape (n_t, n_p).

        Returns:
            The table, and the exact flux [X sr] of the bilinear distribution.

        Raises:
            ValueError: If the distribution holds no flux.
        """
        steps = 0.5 * (intensity[:, 1:] + intensity[:, :-1]) * np.diff(phi)
        phi_integral = np.zeros_like(intensity)
        phi_integral[:, 1:] = np.cumsum(steps, axis=1)
        ring = phi_integral[:, -1]
        slope = np.diff(ring) / np.diff(theta)
        cells = _cell_integral(theta[:-1], ring[:-1], slope, theta[1:])
        cumulative = np.concatenate([[0.0], np.cumsum(np.maximum(cells, 0.0))])
        flux = float(cumulative[-1])
        if not flux > 0.0:
            raise ValueError("The intensity distribution is zero everywhere.")
        table = cls(
            theta=theta,
            phi=phi,
            intensity=intensity / flux,
            theta_cdf=cumulative / flux,
            phi_integral=phi_integral / flux,
        )
        return table, flux

    def sample(self, u1: np.ndarray, u2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Invert the cumulative distribution.

        Args:
            u1: Uniforms in [0, 1) for the polar angle, shape (N,).
            u2: Uniforms in [0, 1) for the azimuth, shape (N,).

        Returns:
            Polar angles and azimuths [rad], each of shape (N,).
        """
        row, theta = self._sample_theta(u1)
        weight = (theta - self.theta[row]) / (self.theta[row + 1] - self.theta[row])
        return theta, self._sample_phi(row, weight, u2)

    def _sample_theta(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the grid interval of each sample and its polar angle."""
        # side="right" skips intervals without flux.
        row = np.searchsorted(self.theta_cdf, u, side="right") - 1
        row = np.clip(row, 0, len(self.theta) - 2)
        start, end = self.theta[row], self.theta[row + 1]
        value = self.phi_integral[row, -1]
        slope = (self.phi_integral[row + 1, -1] - value) / (end - start)
        target = u - self.theta_cdf[row]

        # Newton steps, replaced by bisection when they leave the bracket.
        low, high = start.copy(), end.copy()
        theta = 0.5 * (low + high)
        for _ in range(_MAX_INVERSION_STEPS):
            error = _cell_integral(start, value, slope, theta) - target
            density = (value + slope * (theta - start)) * np.sin(theta)
            low = np.where(error <= 0.0, theta, low)
            high = np.where(error > 0.0, theta, high)
            step = np.divide(
                error, density, out=np.full_like(error, np.inf), where=density > 0.0
            )
            proposal = theta - step
            inside = (proposal >= low) & (proposal <= high)
            proposal = np.where(inside, proposal, 0.5 * (low + high))
            converged = np.max(np.abs(proposal - theta), initial=0.0) < 1e-13
            theta = proposal
            if converged:
                break
        return row, theta

    def _sample_phi(
        self, row: np.ndarray, weight: np.ndarray, u: np.ndarray
    ) -> np.ndarray:
        """Sample the azimuth at a polar angle, ``weight`` into interval ``row``.

        Between two rows the intensity is a blend of both, and so is its
        integral over azimuth. Within a cell the intensity is linear in azimuth.
        """

        def blend(table: np.ndarray, column: np.ndarray | int) -> np.ndarray:
            return (1.0 - weight) * table[row, column] + weight * table[row + 1, column]

        target = u * blend(self.phi_integral, -1)
        low = np.zeros(len(u), dtype=np.int64)
        high = np.full(len(u), len(self.phi) - 1, dtype=np.int64)
        while np.any(high - low > 1):
            middle = (low + high) // 2
            below = blend(self.phi_integral, middle) <= target
            low, high = np.where(below, middle, low), np.where(below, high, middle)

        width = self.phi[low + 1] - self.phi[low]
        first, last = blend(self.intensity, low), blend(self.intensity, low + 1)
        area = np.maximum(target - blend(self.phi_integral, low), 0.0) / width
        root = np.sqrt(np.maximum(first**2 + 2.0 * (last - first) * area, 0.0))
        denominator = first + root
        fraction = np.divide(
            2.0 * area, denominator, out=np.zeros_like(area), where=denominator > 0.0
        )
        return self.phi[low] + width * np.minimum(fraction, 1.0)


def _constant_or_array(value: Any, num: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(value, dtype=float), (num,)).copy()


class IESSource(BaseNSQSource):
    """Source that emits like the luminaire measured in an IES file.

    Local +z is vertical angle 0 (nadir) and local +x is horizontal angle 0.
    Horizontal angles run counterclockwise seen from above the luminaire, which
    is from behind: horizontal angle 90 is local **-y**. To hang a luminaire in
    a world whose z axis points up, rotate it by pi about x.

    Between the angles of the file, the intensity is interpolated bilinearly.
    Every point of a disk or rectangle emits this same distribution.

    Attributes:
        cs: Coordinate system.
        spectrum: Wavelength distribution.
        total_flux: Total emitted flux [W].
        photometry: Contents of the file.
        table: The distribution that is sampled, in local angles.
        emitter: ``"point"``, ``"disk"`` or ``"rect"``.
        size: Diameter of the disk, or extents of the rectangle along local x
            and y [mm]; ``None`` for a point.
        medium: Medium the source is embedded in.
    """

    def __init__(
        self,
        cs: CoordinateSystem,
        photometry: IESPhotometry,
        spectrum: Spectrum | None,
        emitter: EmitterShape = "point",
        size: float | tuple[float, float] | None = None,
        total_flux: Any = None,
        medium: NSQMaterial | None = None,
    ) -> None:
        """Initialize IESSource.

        Args:
            cs: Coordinate system.
            photometry: Result of
                :func:`~optiland.nonsequential.ies_format.read_ies`.
            spectrum: Wavelength distribution; also converts lumens to watts.
            emitter: Shape of the emitting area.
            size: See the class attribute. Required unless ``emitter`` is
                ``"point"``.
            total_flux: Total emitted flux [W]. Defaults to that of the file.
            medium: Medium the source is embedded in (default: vacuum).

        Raises:
            ValueError: If the spectrum is missing or not visible, or if
                ``size`` does not fit the emitter.
        """
        if spectrum is None:
            raise ValueError(
                "An IES source needs a spectrum: the file is in candela and the "
                "trace in watts. Pass spectrum=."
            )
        horizontal, candela = photometry.expanded()
        # Local azimuth is minus the horizontal angle; reversing keeps it rising.
        table, lumens = IntensityTable.build(
            np.radians(photometry.vertical_deg),
            np.radians(360.0 - horizontal[::-1]),
            candela[:, ::-1],
        )
        if total_flux is None:
            total_flux = lumens_to_watts(lumens, spectrum)
        super().__init__(cs, spectrum, total_flux)
        self.photometry = photometry
        self.table = table
        self.emitter = emitter
        self.size = self._check_size(emitter, size)
        self.medium = medium

    @staticmethod
    def _check_size(emitter: str, size: Any) -> float | tuple[float, float] | None:
        """Return ``size`` as plain floats after checking it."""
        counts = {"point": 0, "disk": 1, "rect": 2}
        if emitter not in counts:
            raise ValueError(
                f"Unknown emitter {emitter!r}; expected 'point', 'disk' or 'rect'."
            )
        items = size if isinstance(size, list | tuple) else (size,)
        values = tuple(
            as_detached_param(v, "size", "IESSource") for v in items if v is not None
        )
        valid = all(np.isfinite(v) and v > 0.0 for v in values)
        if len(values) != counts[emitter] or not valid:
            raise ValueError(
                f"size={size!r} does not fit emitter={emitter!r}: a point has no "
                "size, a disk needs its diameter and a rect needs "
                "(x extent, y extent), in mm and positive."
            )
        if emitter == "point":
            return None
        return values[0] if emitter == "disk" else values

    def generate(self, ray_id: np.ndarray, rng: NSQRng) -> NSQRayBundle:
        """Generate rays in global coordinates.

        Args:
            ray_id: Unique identifiers for the rays to generate, shape (N,).
            rng: Keyed PCG32 RNG.

        Returns:
            NSQRayBundle with all rays alive.
        """
        num_rays = len(ray_id)
        bounce0 = np.zeros(num_rays, dtype=np.int32)
        translation, rot = _get_transform(self.cs)

        def draw(slot: EventSlot) -> np.ndarray:
            return rng.uniform(ray_id, bounce0, slot)

        position = np.zeros((num_rays, 3))
        if self.emitter == "disk":
            radius = 0.5 * self.size * np.sqrt(draw(EventSlot.SOURCE_U1))
            angle = 2.0 * np.pi * draw(EventSlot.SOURCE_U2)
            position[:, 0] = radius * np.cos(angle)
            position[:, 1] = radius * np.sin(angle)
        elif self.emitter == "rect":
            position[:, 0] = (draw(EventSlot.SOURCE_U1) - 0.5) * self.size[0]
            position[:, 1] = (draw(EventSlot.SOURCE_U2) - 0.5) * self.size[1]

        theta, phi = self.table.sample(
            draw(EventSlot.SOURCE_U3), draw(EventSlot.SOURCE_U4)
        )
        sin_theta = np.sin(theta)
        direction = np.stack(
            [sin_theta * np.cos(phi), sin_theta * np.sin(phi), np.cos(theta)], axis=1
        )

        position = position @ rot.T + translation
        direction = direction @ rot.T
        wavelength = self.spectrum.sample(ray_id, bounce0, rng)
        n = 1.0 if self.medium is None else self.medium.n(wavelength)
        k = 0.0 if self.medium is None else self.medium.k(wavelength)
        return NSQRayBundle(
            x=position[:, 0].copy(),
            y=position[:, 1].copy(),
            z=position[:, 2].copy(),
            L=direction[:, 0].copy(),
            M=direction[:, 1].copy(),
            N=direction[:, 2].copy(),
            # Keeps the autograd graph if total_flux is a tensor.
            flux=be.ones(num_rays) * (self.total_flux / num_rays),
            wavelength=wavelength,
            n_current=_constant_or_array(n, num_rays),
            bounce=bounce0,
            alive=np.ones(num_rays, dtype=bool),
            ray_id=ray_id,
            k_current=_constant_or_array(k, num_rays),
        )
