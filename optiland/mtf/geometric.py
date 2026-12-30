"""Geometric Modulation Transfer Function (MTF) Module.

This module provides the GeometricMTF class for computing the MTF
of an optical system based on spot diagram data.

Kramer Harrison, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt

import optiland.backend as be
from optiland.analysis import SpotDiagram
from optiland.analysis.base import BaseAnalysis
from optiland.psf._polychromatic import resolve_spectrum
from optiland.utils import get_working_FNO

from ._polychromatic import (
    combine_otfs,
    diffraction_limit,
    polychromatic_diffraction_limit,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from optiland._types import BEArray, DistributionType, ScalarOrArray
    from optiland.analysis.spot_diagram.core import SpotData
    from optiland.optic import Optic


def _cutoff_fno(optic: Optic, wavelength: float) -> ScalarOrArray:
    """Returns the on-axis working F-number that sets the diffraction cutoff.

    Args:
        optic (Optic): The optical system.
        wavelength (float): The wavelength in µm.

    Returns:
        float or be.ndarray: The working F-number, or the paraxial one if the
        rays it needs do not trace.
    """
    try:
        return get_working_FNO(optic, (0, 0), wavelength)
    except ValueError:
        # A spot can be computed for a lens that loses rays, so losing the
        # chief ray or all marginal rays must not stop the analysis.
        return optic.paraxial.FNO()


class GeometricMTF(SpotDiagram):
    """Smith, Modern Optical Engineering 3rd edition, Section 11.9

    This class represents the Geometric MTF (Modulation Transfer Function) of
    an optical system. It inherits from the SpotDiagram class.

    With several wavelengths, the transforms of their spots are added as complex
    numbers, about one origin on the image surface, so lateral color is included.
    Each is first scaled by the diffraction limit of its wavelength, and weighted
    by the wavelength weight times the power that reaches the image. Within one
    wavelength, all rays that reach the image count equally.

    Args:
        optic (Optic): The optical system for which to calculate the MTF.
        fields (str or list, optional): The field points at which to calculate
            the MTF. Defaults to 'all'.
        wavelength (str, float or list, optional): 'primary', a value in µm,
            'all' (the wavelengths and weights of the optic) or a list of values
            with equal weights. Defaults to 'primary'.
        num_rays (int, optional): The number of rays to trace for each field
            point. Defaults to 100.
        distribution (str, optional): The distribution of rays within each
            field point. Defaults to 'uniform'.
        num_points (int, optional): The number of points to sample in the MTF
            curve. Defaults to 256.
        max_freq (str or float, optional): The maximum frequency to consider
            in the MTF curve. Defaults to 'cutoff'.
        scale (bool, optional): Whether to scale the MTF curve using the
            diffraction-limited curve at the cutoff (see `cutoff_freq`).
            Defaults to True.

    Attributes:
        num_points (int): The number of points to sample in the MTF curve.
        scale (bool): Whether to scale the MTF curve.
        cutoff_freq (float): The diffraction cutoff frequency
            ``1 / (wavelength * F/#)``, with the on-axis working F/# for all
            fields (the paraxial one if its rays do not trace). The highest one
            if there are several wavelengths.
        max_freq (float): The maximum frequency to consider in the MTF curve,
            `cutoff_freq` unless a value was given.
        freq (be.ndarray): The frequency values for the MTF curve.
        mtf (list): The MTF data for each field point. Each element is a list
            containing tangential and sagittal MTF data (`be.ndarray`) for a field.
        diff_limited_mtf (be.ndarray): The diffraction-limited MTF curve. With
            several wavelengths, the mean of their curves, weighted by the power
            on axis, computed on first access.

    Methods:
        view(figsize=(12, 4), add_reference=False): Plots the MTF curve.
        _generate_mtf_data(): Generates the MTF data for each field point.
        _compute_field_data(xi, v, scale_factor): Computes the MTF data for a
            given field point.
        _plot_field(ax, mtf_data, field, color): Plots the MTF data for a
            given field point.

    """

    # SpotDiagram's results do not describe this analysis.
    _results_dict = BaseAnalysis._results_dict
    _results_units = BaseAnalysis._results_units

    def __init__(
        self,
        optic: Optic,
        fields: str | list = "all",
        wavelength: str | float | list[float] = "primary",
        num_rays=100,
        distribution: DistributionType = "uniform",
        num_points=256,
        max_freq="cutoff",
        scale=True,
    ):
        self.num_points = num_points
        self.scale = scale

        spectrum = resolve_spectrum(optic, wavelength)
        values = [point.value for point in spectrum]
        # wavelength must be converted to mm for frequency units cycles/mm
        self._cutoffs = [1 / (v * 1e-3 * _cutoff_fno(optic, v)) for v in values]
        self.cutoff_freq = max(self._cutoffs)
        if max_freq == "cutoff":
            self.max_freq = self.cutoff_freq
        else:
            # If a specific max_freq is provided, use it directly
            self.max_freq = max_freq

        super().__init__(optic, fields, values, num_rays, distribution)
        self.wavelengths = spectrum  # with the weights

        self.freq = be.linspace(0, self.max_freq, num_points)
        self.mtf, self.diff_limited_mtf = self._generate_mtf_data()

    @property
    def diff_limited_mtf(self) -> ScalarOrArray:
        """The diffraction-limited MTF curve, 1 if ``scale`` is False."""
        if self._diff_limited_mtf is None:
            # Several wavelengths are weighted by their power on axis, which
            # takes a trace per wavelength that the MTF itself does not need.
            self._diff_limited_mtf = polychromatic_diffraction_limit(
                self.optic, self.wavelengths, self.freq, self._cutoffs
            )
        return self._diff_limited_mtf

    @diff_limited_mtf.setter
    def diff_limited_mtf(self, value: ScalarOrArray | None) -> None:
        self._diff_limited_mtf = value

    def view(
        self,
        fig_to_plot_on: Figure | None = None,
        figsize: tuple[float, float] = (12, 4),
        add_reference: bool = False,
    ) -> tuple[Figure, Axes]:
        """Plots the MTF curve.

        Args:
            fig_to_plot_on (plt.Figure, optional): The figure to plot on.
                If provided, the existing figure is cleared and reused.
                Defaults to None, which creates a new figure.
            figsize (tuple, optional): The size of the figure.
                Defaults to (12, 4).
            add_reference (bool, optional): Whether to add the diffraction
                limit reference curve. Defaults to False.

        Returns:
            tuple: A tuple containing the matplotlib figure and axes objects.
                If `fig_to_plot_on` is provided, the existing figure is cleared
                and reused; otherwise, a new figure is created.

        """

        is_gui_embedding = fig_to_plot_on is not None

        if is_gui_embedding:
            current_fig = fig_to_plot_on
            current_fig.clear()
            ax = current_fig.add_subplot(111)
        else:
            current_fig, ax = plt.subplots(figsize=figsize)

        for k, data in enumerate(self.mtf):
            self._plot_field(ax, data, self.fields[k], color=f"C{k}")

        if add_reference:
            ax.plot(
                be.to_numpy(self.freq),
                be.to_numpy(self.diff_limited_mtf),
                "k--",
                label="Diffraction Limit",
            )

        ax.legend(bbox_to_anchor=(1.05, 0.5), loc="center left")
        ax.set_xlim([0, be.to_numpy(self.max_freq)])
        ax.set_ylim([0, 1])
        ax.set_xlabel("Frequency (cycles/mm)", labelpad=10)
        ax.set_ylabel("Modulation", labelpad=10)
        current_fig.tight_layout()
        ax.grid(alpha=0.25)
        if is_gui_embedding and hasattr(current_fig, "canvas"):
            current_fig.canvas.draw_idle()
        return current_fig, ax

    def _generate_mtf_data(self):
        """Generates the MTF data for each field point.

        Returns:
            tuple: A tuple containing the MTF data for each field point and
                the scale factor. The scale factor is None with several
                wavelengths and `scale`, which scale each wavelength by its own
                limit.

        """
        if len(self.wavelengths) > 1:
            mtf = [self._polychromatic_mtf(spots) for spots in self.data]
            return mtf, None if self.scale else 1

        if self.scale:
            scale_factor = diffraction_limit(self.freq, self._cutoffs[0])
        else:
            scale_factor = 1

        mtf = []
        for field_data in self.data:
            spot_data_item = field_data[0]
            xi, yi = spot_data_item.x, spot_data_item.y
            mtf.append(
                [
                    self._compute_field_data(yi, self.freq, scale_factor),
                    self._compute_field_data(xi, self.freq, scale_factor),
                ],
            )
        return mtf, scale_factor

    def _polychromatic_mtf(self, spots: list[SpotData]) -> list[BEArray]:
        """Computes the MTF of one field over several wavelengths.

        Args:
            spots (list[SpotData]): The spot of each wavelength.

        Returns:
            list[be.ndarray]: The tangential and sagittal MTF.
        """
        powers = [
            point.weight * be.sum(spot.intensity)
            for point, spot in zip(self.wavelengths, spots, strict=True)
        ]
        mtf = []
        for axis in ("y", "x"):
            otfs = []
            for spot, cutoff in zip(spots, self._cutoffs, strict=True):
                if spot.x.shape[0] == 0:  # no ray, and no power
                    otfs.append(be.zeros_like(self.freq))
                    continue
                A, x, _ = self._line_spread(getattr(spot, axis))
                kernel = be.exp(-2j * be.pi * be.outer(self.freq, x))
                otf = be.matmul(be.to_complex(kernel), be.to_complex(A)) / be.sum(A)
                scale = diffraction_limit(self.freq, cutoff) if self.scale else 1
                otfs.append(otf * scale)
            mtf.append(combine_otfs(otfs, powers))
        return mtf

    def _line_spread(self, xi: BEArray) -> tuple[BEArray, BEArray, BEArray]:
        """Returns the ray counts, the bin centers and the bin width of a spot."""
        A, edges = be.histogram(xi, bins=self.num_points + 1)
        x = (edges[1:] + edges[:-1]) / 2
        return A, x, x[1] - x[0]

    def _compute_field_data(
        self, xi: BEArray, v: BEArray, scale_factor: ScalarOrArray
    ) -> BEArray:
        """Computes the MTF data for a given field point.

        Args:
            xi (be.ndarray): The coordinate values (x or y) of the field point.
            v (be.ndarray): The frequency values for the MTF curve.
            scale_factor (float or be.ndarray): The scale factor for the MTF curve.

        Returns:
            be.ndarray: The MTF data for the field point.

        """
        A, x, _ = self._line_spread(xi)

        # All frequencies at once. The bin width cancels in the normalization.
        phase = 2 * be.pi * be.outer(v, x)
        total = be.sum(A)
        Ac = be.matmul(be.cos(phase), A) / total
        As = be.matmul(be.sin(phase), A) / total
        return be.sqrt(Ac**2 + As**2) * scale_factor

    def _plot_field(
        self, ax: Axes, mtf_data: list[BEArray], field: tuple[float, float], color: str
    ):
        """Plots the MTF data for a given field point.

        Args:
            ax (matplotlib.axes.Axes): The matplotlib axes object.
            mtf_data (list[be.ndarray]): The MTF data for the field point,
                containing tangential and sagittal MTF arrays.
            field (tuple[float, float]): The field point coordinates (Hx, Hy).
            color (str): The color of the plotted lines.

        """
        ax.plot(
            be.to_numpy(self.freq),
            be.to_numpy(mtf_data[0]),
            label=f"Hx: {field.coord[0]:.1f}, Hy: {field.coord[1]:.1f}, Tangential",
            color=color,
            linestyle="-",
        )
        ax.plot(
            be.to_numpy(self.freq),
            be.to_numpy(mtf_data[1]),
            label=f"Hx: {field.coord[0]:.1f}, Hy: {field.coord[1]:.1f}, Sagittal",
            color=color,
            linestyle="--",
        )
