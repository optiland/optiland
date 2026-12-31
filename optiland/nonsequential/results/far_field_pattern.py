"""Far-field angular pattern result for Non-Sequential Raytracing.

Kramer Harrison, 2026
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import numpy as np

from optiland.nonsequential.ies_format import write_ies
from optiland.nonsequential.results._variance import (
    relative_error_of_sum,
    variance_of_sum,
)
from optiland.nonsequential.units import lumens_to_watts

if TYPE_CHECKING:
    from pathlib import Path

    from optiland.nonsequential.sources.base import Spectrum


class FarFieldPattern:
    """Angular flux distribution in the far field.

    Attributes:
        intensity: Intensity [W/sr], shape (n_theta, n_phi).
        theta: Polar angle bin centres [deg], shape (n_theta,).
        phi: Azimuthal angle bin centres [deg], shape (n_phi,).
        total_flux: Total flux recorded [W].
        num_rays_hit: Number of rays recorded.
        flux: Per-bin flux [W], shape (n_theta, n_phi), or ``None`` if not recorded.
        flux_sq: Per-bin sum of squared per-ray contributions [W^2], same
            shape as ``flux``, or ``None``.
        num_rays_launched: Rays launched in the trace (set after the trace;
            0 if unknown).
        backward_flux: Part of ``total_flux`` [W] that arrived against the local
            +z axis of the detector and was folded into the same bins, or
            ``None`` if unknown.
    """

    def __init__(
        self,
        intensity: np.ndarray,
        theta: np.ndarray,
        phi: np.ndarray,
        total_flux: float,
        num_rays_hit: int,
        flux: np.ndarray | None = None,
        flux_sq: np.ndarray | None = None,
        num_rays_launched: int = 0,
        backward_flux: float | None = None,
    ) -> None:
        """Initialize FarFieldPattern.

        Args:
            intensity: Intensity [W/sr], shape (n_theta, n_phi).
            theta: Polar angle centres [deg].
            phi: Azimuthal angle centres [deg].
            total_flux: Total detected flux [W].
            num_rays_hit: Number of rays that contributed.
            flux: Per-bin flux [W]. Defaults to None.
            flux_sq: Per-bin sum of squared ray contributions. Defaults to None.
            num_rays_launched: Rays launched in the trace. Defaults to 0.
            backward_flux: Flux that arrived against local +z [W]. Defaults to
                None (unknown).
        """
        self.intensity = intensity
        self.theta = theta
        self.phi = phi
        self.total_flux = float(total_flux)
        self.num_rays_hit = int(num_rays_hit)
        self.flux = flux
        self.flux_sq = flux_sq
        self.num_rays_launched = int(num_rays_launched)
        self.backward_flux = backward_flux

    @property
    def variance(self) -> np.ndarray | None:
        """Per-bin variance of the flux estimate [W^2], or ``None``.

        ``max(flux_sq - flux**2 / N, 0)`` with ``N = num_rays_launched``
        (fixed-N estimator of the variance of a sum of N iid ray
        contributions). With several sources ``N`` is the total ray count,
        which overestimates the variance (conservative). If ``N`` is unknown
        (0) the estimate falls back to ``flux_sq``.
        """
        if self.flux_sq is None or self.flux is None:
            return None
        return variance_of_sum(self.flux, self.flux_sq, self.num_rays_launched)

    @property
    def relative_error(self) -> np.ndarray | None:
        """Per-bin ``sqrt(variance) / flux``; NaN on unlit bins (flux <= 0)."""
        var = self.variance
        if var is None:
            return None
        return relative_error_of_sum(self.flux, var)

    def plot(self, ax=None, projection: str = "polar", **kwargs):
        """Plot the intensity against the polar angle, averaged over azimuth.

        Args:
            ax: Optional Matplotlib Axes. If None, a new figure is created.
            projection: Plot projection type ('polar' or 'cartesian').
            **kwargs: Additional arguments passed to the plot function.

        Returns:
            The Matplotlib Figure object.
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()

        # The bins hold W/sr: a sum would grow with the number of azimuth bins.
        intensity_1d = self.intensity.mean(axis=1)
        ax.plot(self.theta, intensity_1d, **kwargs)
        ax.set_xlabel("theta [deg]")
        ax.set_ylabel("Intensity [W/sr] (mean over phi)")
        ax.set_title(f"Far-Field Pattern -- {self.num_rays_hit} rays")
        return fig

    def save(self, path: str | Path) -> None:
        """Save far-field pattern to a .npz file.

        Args:
            path: Output file path.
        """
        np.savez(
            path,
            intensity=self.intensity,
            theta=self.theta,
            phi=self.phi,
            total_flux=self.total_flux,
            num_rays_hit=self.num_rays_hit,
        )

    def to_ies(
        self,
        path: str | Path,
        *,
        spectrum_for_photometry: Spectrum,
        theta_step: float | None = None,
        phi_step: float | None = None,
    ) -> None:
        """Write the pattern as an LM-63-2019 file with Type C candela.

        The file describes the light that crossed the detector, in the detector's
        own frame: local +z is vertical angle 0 (nadir), local +x is horizontal
        angle 0, and local -y is horizontal angle 90, as for
        :class:`~optiland.nonsequential.sources.ies.IESSource`. A luminaire
        keeps its angles if the detector has the same rotation as its source.

        The detector is a plane, so the file covers vertical angles 0 to 90 only.
        Light that leaves the luminaire backwards does not cross the detector and
        is missing from the file.

        Each bin is a mean over its solid angle. The value at a file angle is
        interpolated linearly between the bins on both sides of it.

        Args:
            path: File to write.
            spectrum_for_photometry: Spectrum of the detected light, which
                converts watts to lumens.
            theta_step: Spacing of the vertical angles [deg]. Must divide 90 and
                not be finer than the bins. Defaults to the bin width.
            phi_step: The same for the horizontal angles, which cover 360. With a
                single azimuth bin the file is rotationally symmetric.

        Raises:
            ValueError: If the spectrum is missing or not visible, if a step does
                not fit, if the bins do not end at 90 deg, or if light arrived
                against local +z or may have done so.
        """
        if spectrum_for_photometry is None:
            raise ValueError("to_ies needs the spectrum of the detected light.")
        self._require_one_hemisphere()
        num_theta, num_phi = self.intensity.shape
        d_theta = 90.0 / num_theta
        if not np.allclose(self.theta, (np.arange(num_theta) + 0.5) * d_theta):
            raise ValueError(
                "to_ies needs polar bins that end at 90 deg: a detector with a "
                "smaller limit collects all light beyond it in its last bin."
            )
        if num_theta < 2:
            raise ValueError("to_ies needs at least 2 polar bins.")
        vertical = _file_angles("theta_step", theta_step, d_theta, 90.0)

        edges = np.radians(np.arange(num_theta + 1) * d_theta)
        exact = np.cos(edges[:-1]) - np.cos(edges[1:])
        nominal = np.sin(np.radians(self.theta)) * np.radians(d_theta)
        mean = np.asarray(self.intensity) * (nominal / exact)[:, None]
        # Where a function linear in theta takes its mean value over the bin.
        moment = np.sin(edges) - edges * np.cos(edges)
        centroid = np.degrees(np.diff(moment) / exact)
        at_theta = _interpolate(vertical, centroid, mean)
        # Azimuth has no meaning on the axis, so all bins measure one value.
        at_theta[0] = _interpolate(vertical[:1], centroid, mean.mean(axis=1))[0]

        if num_phi == 1:
            if phi_step is not None:
                raise ValueError("phi_step needs more than 1 azimuth bin.")
            horizontal, watts_per_sr = np.array([0.0]), at_theta
        else:
            horizontal = _file_angles("phi_step", phi_step, 360.0 / num_phi, 360.0)
            local = 180.0 - (horizontal + 180.0) % 360.0  # minus the file angle
            watts_per_sr = np.stack(
                [np.interp(local, self.phi, row, period=360.0) for row in at_theta]
            )
        candela = np.maximum(watts_per_sr, 0.0) / lumens_to_watts(
            1.0, spectrum_for_photometry
        )
        write_ies(
            path,
            vertical,
            horizontal,
            candela,
            keywords={
                "TEST": "Simulation",
                "TESTLAB": "Optiland",
                "ISSUEDATE": f"{date.today():%d-%b-%Y}",
                "MANUFAC": "Unknown",
                "OTHER": "Light at vertical angles above 90 deg was not simulated.",
            },
        )

    def _require_one_hemisphere(self) -> None:
        """Raise unless all light arrived along local +z."""
        if self.backward_flux is None:
            raise ValueError(
                "to_ies cannot tell from which side the light reached this detector: "
                "the result does not say so (backward_flux is None). Trace with an "
                "engine that records it, such as backend='numpy'."
            )
        if self.backward_flux > 0.0:
            raise ValueError(
                f"{self.backward_flux:g} W reached this detector against its local "
                "+z axis. Its bins cannot separate both directions, so the file "
                "would be wrong. Turn the detector so that all light travels along "
                "its +z axis."
            )


def _file_angles(
    name: str, step: float | None, bin_width: float, end: float
) -> np.ndarray:
    """Return the angles from 0 to ``end`` at a step that was checked."""
    count = round(end / (bin_width if step is None or step <= 0.0 else step))
    if step is not None and not (count >= 1 and np.isclose(count * step, end)):
        raise ValueError(f"{name} must divide {end:g} deg, got {step:g}.")
    if step is not None and step < bin_width * (1.0 - 1e-9):
        raise ValueError(
            f"{name}={step:g} is finer than the detector bins ({bin_width:g} deg)."
        )
    return np.linspace(0.0, end, count + 1)


def _interpolate(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Interpolate along the first axis; extend the end segments linearly."""
    i = np.clip(np.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    weight = (x - xp[i]) / (xp[i + 1] - xp[i])
    weight = weight.reshape(-1, *([1] * (fp.ndim - 1)))
    return (1.0 - weight) * fp[i] + weight * fp[i + 1]
