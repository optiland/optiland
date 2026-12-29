"""
This module defines the OPD class.

Kramer Harrison, 2024
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import QhullError, cKDTree

import optiland.backend as be
from optiland.utils import resolve_wavelength

from ._rms import weighted_rms
from .wavefront import Wavefront

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import Axes3D
    from numpy.typing import NDArray

    from optiland._types import DistributionType, PlotProjection
    from optiland.optic.optic import Optic
    from optiland.wavefront.strategy import WavefrontStrategyType


class OPDData(TypedDict):
    """Per-field OPD sample grid: pupil coordinates and wavefront error."""

    x: NDArray
    y: NDArray
    z: NDArray


class OPD(Wavefront):
    """Represents an Optical Path Difference (OPD) wavefront.

    Args:
        optic (Optic): The optic object.
        field (tuple): The field at which to calculate the OPD.
        wavelength (str | float): The wavelength of the wavefront. Can be 'primary'
            or a float value.
        num_rays (int, optional): The sampling parameter that determines the number of
            rays in the pupil. Its meaning depends on the value of `distribution`.
            Defaults to 15.
        distribution (DistributionType, optional): The pupil sampling distribution.
            Defaults to "hexapolar".
        strategy (str): The calculation strategy to use. Supported options are
            "chief_ray", "centroid", and "best_fit".
            Defaults to "chief_ray".
        afocal (bool): If True, uses a planar reference geometry for afocal systems.
            If False, uses a spherical reference geometry. Defaults to False.
        remove_tilt (bool): If True, removes tilt from the OPD data. The
            piston stays. Defaults to False.
        **kwargs: Additional keyword arguments passed to the strategy.

    Attributes:
        optic (Optic): The optic object.
        field (tuple[float, float]): The field coordinates (Hx, Hy).
        wavelength (float): The wavelength of the wavefront in micrometers.
        num_rays (int): The number of rays (or rings for hexapolar distribution) to use
            for pupil sampling.
        distribution (BaseDistribution): The pupil sampling distribution instance.
        data (dict): A dictionary mapping (field, wavelength) tuples to
            `WavefrontData` objects. Inherited from `Wavefront`.

    Methods:
        view(projection='2d', num_points=256, figsize=(7, 5.5)): Visualizes
            the OPD wavefront.
        rms(): Calculates the root mean square (RMS) of the OPD wavefront.

    Notes:
        The interpretation of the `num_rays` argument depends on the value of
        `distribution`. For example, if `distribution` is `hexapolar`, `num_rays`
        specifies the number of rings, whereas when `distribution` is `uniform`, it
        specifies the total number of rays per axis.

        The `afocal` argument is forwarded to `Wavefront.__init__()` via `kwargs`.

    """

    def __init__(
        self,
        optic: Optic,
        field: tuple[float, float],
        wavelength: str | float,
        num_rays: int = 15,
        distribution: DistributionType = "hexapolar",
        strategy: WavefrontStrategyType = "chief_ray",
        remove_tilt: bool = False,
        **kwargs,
    ) -> None:
        resolved_wavelength = resolve_wavelength(optic, wavelength)
        super().__init__(
            optic,
            fields=[field],
            wavelengths=[resolved_wavelength],
            num_rays=num_rays,
            distribution=distribution,
            strategy=strategy,
            remove_tilt=remove_tilt,
            **kwargs,
        )

    def view(
        self,
        fig_to_plot_on: Figure | None = None,
        projection: PlotProjection = "2d",
        num_points: int = 256,
        figsize: tuple[float, float] = (7, 5.5),
    ) -> tuple[Figure, Axes]:
        """Visualizes the OPD wavefront.

        Args:
            fig_to_plot_on (plt.Figure, optional): The figure to plot on.
                If None, a new figure is created.
            projection (str, optional): The projection type. Defaults to '2d'.
            num_points (int, optional): The number of points for interpolation.
                Defaults to 256.
            figsize (tuple, optional): The figure size. Defaults to (7, 5.5).
        Returns:
            tuple: A tuple containing the figure and axes objects.
        Raises:
            ValueError: If the projection is not '2d' or '3d', or if too few
                rays are usable to build the map (see `generate_opd_map`).
        """
        # Built before any figure work, so a failure leaves no empty figure
        # behind and does not wipe the one passed in.
        opd_map = self.generate_opd_map(num_points)

        is_gui_embedding = fig_to_plot_on is not None
        if is_gui_embedding:
            current_fig = cast("Figure", fig_to_plot_on)
            current_fig.clear()
            ax = (
                current_fig.add_subplot(111)
                if projection == "2d"
                else current_fig.add_subplot(111, projection="3d")
            )
        else:
            current_fig, ax = (
                plt.subplots(figsize=figsize)
                if projection == "2d"
                else plt.subplots(figsize=figsize, subplot_kw={"projection": "3d"})
            )

        if projection == "2d":
            self._plot_2d(data=opd_map, ax=ax)
        elif projection == "3d":
            self._plot_3d(fig=current_fig, ax=ax, data=opd_map)
        else:
            raise ValueError('OPD projection must be "2d" or "3d".')

        if is_gui_embedding and hasattr(current_fig, "canvas"):
            current_fig.canvas.draw_idle()
        return current_fig, ax

    def rms(self) -> be.ndarray:
        """Calculates the root mean square (RMS) of the OPD wavefront.

        The RMS is taken about the weighted mean OPD, so piston does not count.
        The weight of a ray is its intensity times the quadrature weight of the
        distribution, if it has one ('hexapolar' and 'gaussian_quad' do).

        Returns:
            float: The RMS value in waves.

        Raises:
            ValueError: If no ray has a non-zero intensity.

        """
        data = self.get_data(self.fields[0], self.wavelengths[0])
        if not be.any(data.intensity > 0):
            raise ValueError(
                "No valid rays with non-zero intensity for RMS calculation."
            )
        return weighted_rms(data, self.distribution)

    def _plot_2d(self, ax: Axes, data: dict[str, NDArray]) -> None:
        """Plots the 2D visualization of the OPD wavefront.

        Args:
            data (dict[str, np.ndarray]): The OPD map data, where keys are 'x', 'y', 'z'
                and values are NumPy arrays suitable for plotting.
            figsize (tuple, optional): The figure size. Defaults to (7, 5.5).

        """
        im = ax.imshow(
            np.flipud(data["z"]), extent=(-1, 1, -1, 1)
        )  # np.flipud is fine here as data['z'] is already numpy

        ax.set_xlabel("Pupil X")
        ax.set_ylabel("Pupil Y")
        ax.set_title(f"OPD Map: RMS={self.rms():.3f} waves")

        cbar = plt.colorbar(im)
        cbar.ax.get_yaxis().labelpad = 15
        cbar.ax.set_ylabel("OPD (waves)", rotation=270)

    def _plot_3d(self, fig: Figure, ax: Axes3D, data: dict[str, NDArray]) -> None:
        """Plots the 3D visualization of the OPD wavefront.

        Args:
            data (dict[str, np.ndarray]): The OPD map data, where keys are 'x', 'y', 'z'
                and values are NumPy arrays suitable for plotting.
            figsize (tuple, optional): The figure size. Defaults to (7, 5.5).

        """
        surf = ax.plot_surface(
            data["x"],
            data["y"],
            data["z"],
            rstride=1,
            cstride=1,
            cmap="viridis",
            linewidth=0,
            antialiased=False,
        )

        ax.set_xlabel("Pupil X")
        ax.set_ylabel("Pupil Y")
        ax.set_zlabel("OPD (waves)")
        ax.set_title(f"OPD Map: RMS={self.rms():.3f} waves")
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.15)
        fig.tight_layout()

    def generate_opd_map(self, num_points: int = 256) -> OPDData:
        """Generates the OPD map data.

        Interpolate retained OPD in waves. A pupil sample is usable if its
        intensity is positive and its OPD is finite; the intensity magnitude
        does not scale the OPD values.

        A map point is NaN if its nearest pupil sample is not usable, so that
        obscured and vignetted regions stay empty. The edge of such a region is
        therefore accurate to about half the ray spacing.

        Args:
            num_points (int, optional): The number of points for interpolation
                along each axis of the grid. Defaults to 256.

        Returns:
            dict[str, np.ndarray]: A dictionary containing the interpolated OPD map,
            with keys 'x', 'y', and 'z'. The values are NumPy arrays.

        Raises:
            ValueError: If fewer than 4 rays are usable, or if the usable rays
                all lie on a line.

        """
        data = self.get_data(self.fields[0], self.wavelengths[0])
        x = be.to_numpy(self.distribution.x)
        y = be.to_numpy(self.distribution.y)
        z = be.to_numpy(data.opd)
        intensity = be.to_numpy(data.intensity)

        # Retain usable samples without scaling their OPD values. A ray lost
        # to total internal reflection can hold NaN OPD and positive intensity.
        usable = (intensity > 0) & np.isfinite(z)

        x_interp, y_interp = np.meshgrid(
            np.linspace(-1, 1, num_points),
            np.linspace(-1, 1, num_points),
        )

        too_few = (
            f"Cannot build the OPD map: {usable.sum()} of {usable.size} rays are "
            "usable (positive intensity and finite OPD), and the map needs at "
            "least 4 that are not on a line. Check apertures and vignetting, or "
            "increase num_rays."
        )
        if usable.sum() < 4:
            raise ValueError(too_few)

        points = np.column_stack((x[usable], y[usable]))
        try:
            z_interp = griddata(points, z[usable], (x_interp, y_interp), method="cubic")
        except QhullError as error:
            raise ValueError(too_few) from error

        # The interpolation only sees usable samples, so it bridges any hole in
        # the pupil. Blank the points that belong to a lost sample. A complete
        # pupil skips this, which keeps its map and its cost as they were.
        if not usable.all():
            samples = cKDTree(np.column_stack((x, y)))
            _, nearest = samples.query(np.stack((x_interp, y_interp), axis=-1))
            z_interp[~usable[nearest]] = np.nan

        data = OPDData(x=x_interp, y=y_interp, z=z_interp)
        return data
