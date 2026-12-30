"""RMS versus Field Analysis

This module enables the calculation of both the RMS spot size and the RMS
wavefront error versus field coordinate of an optical system.

Kramer Harrison, 2024
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.analysis._plotting import finalize_figure, prepare_axes
from optiland.analysis.base import BaseAnalysis
from optiland.analysis.spot_diagram import SpotDiagram
from optiland.wavefront import Wavefront
from optiland.wavefront._rms import weighted_rms

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from optiland.optic import Optic


def _plot_field_series(
    ax: Axes, field_y, series_data, wavelengths, y_label: str
) -> None:
    """Plot one line per wavelength of `series_data` vs. normalized Y field.

    Shared by RmsSpotSizeVsField.view() and RmsWavefrontErrorVsField.view(),
    which differ only in which precomputed array and axis label they plot.
    """
    field_y_np = be.to_numpy(field_y)
    data_np = be.to_numpy(series_data)

    for i, wp in enumerate(wavelengths):
        ax.plot(field_y_np, data_np[:, i], label=f"{wp.value:.4f} µm")

    ax.set_xlabel("Normalized Y Field Coordinate")
    ax.set_ylabel(y_label)
    ax.legend(bbox_to_anchor=(1.05, 0.5), loc="center left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.grid()


class _FieldSeriesViewMixin:
    """Private ``view()`` shared by the RMS-versus-field analyses.

    Subclasses provide ``_field``, ``wavelengths``, ``_series`` (the precomputed
    array to plot) and ``_series_label`` (the y-axis label).
    """

    _series_label: str

    @property
    def _series(self):
        """The precomputed array plotted against the Y field."""
        raise NotImplementedError

    def view(
        self,
        fig_to_plot_on: Figure | None = None,
        figsize: tuple[float, float] = (7, 4.5),
        *,
        show: bool = True,
    ) -> tuple[Figure, Axes]:
        """
        Plots the RMS value versus the normalized Y field coordinate for each
        analysis wavelength.

        Parameters
        ----------
        fig_to_plot_on : plt.Figure, optional
            An existing matplotlib Figure to plot on. If provided, the plot will be
            embedded in this figure.
            If None (default), a new figure will be created.
        figsize : tuple of float, optional
            Size of the figure to create if `fig_to_plot_on` is None.
            Default is (7, 4.5).
        show : bool, optional
            If True (default), calls plt.show(). Set False for headless use.

        Returns
        -------
        tuple[Figure, Axes]
            The matplotlib Figure and Axes objects containing the plot.

        Notes
        -----
        - Each wavelength is plotted as a separate line for clarity and legend
          handling.
        - The legend is placed outside the plot area for better readability.
        - The method is suitable for both standalone plotting and GUI embedding.
        """
        current_fig, ax, is_gui_embedding = prepare_axes(fig_to_plot_on, figsize)

        _plot_field_series(
            ax,
            self._field[:, 1],
            self._series,
            self.wavelengths,
            self._series_label,
        )

        current_fig.tight_layout()
        finalize_figure(current_fig, is_gui_embedding, show)
        return current_fig, ax


class RmsSpotSizeVsField(_FieldSeriesViewMixin, SpotDiagram):
    """RMS Spot Size versus Field Coordinate.

    This class is used to analyze the RMS spot size versus field coordinate
    of an optical system.

    Args:
        optic (Optic): the optical system.
        num_fields (int): the number of fields. Default is 64.
        wavelengths (list): the wavelengths to be analyzed. Default is 'all'.
        num_rings (int): the number of rings. Default is 6.
        distribution (str): the distribution of the fields.
            Default is 'hexapolar'.

    """

    # SpotDiagram's results do not describe this analysis.
    _results_dict = BaseAnalysis._results_dict
    _results_units = BaseAnalysis._results_units
    _series_label = "RMS Spot Size (mm)"

    @property
    def _series(self):
        """The RMS spot radius array plotted against the Y field."""
        return self._spot_size

    def __init__(
        self,
        optic,
        num_fields: int = 64,
        wavelengths="all",
        num_rings: int = 6,
        distribution: str = "hexapolar",
    ):
        self.num_fields = num_fields
        fields = [(0, Hy) for Hy in be.linspace(0, 1, num_fields)]
        super().__init__(optic, fields, wavelengths, num_rings, distribution)

        self._field = be.array(fields)
        self._spot_size = be.array(self.rms_spot_radius())


class RmsWavefrontErrorVsField(_FieldSeriesViewMixin, Wavefront):
    """RMS Wavefront Error versus Field Coordinate.

    This class is used to analyze the RMS wavefront error versus field
    coordinate of an optical system. Each value is the RMS about the mean OPD
    (piston removed), as in :meth:`optiland.wavefront.OPD.rms`.

    Args:
        optic (Optic): the optical system.
        num_fields (int): the number of fields. Default is 32.
        wavelengths (list): the wavelengths to be analyzed. Default is 'all'.
        num_rays (int): the pupil sampling parameter. For 'hexapolar' this is
            the number of rings N (``1 + 3 * N * (N + 1)`` rays per field).
            Default is 12.
        distribution (str): the distribution of the fields.
            Default is 'hexapolar'.

    """

    _series_label = "RMS Wavefront Error (waves)"

    @property
    def _series(self):
        """The RMS wavefront error array plotted against the Y field."""
        return self._wavefront_error

    def __init__(
        self,
        optic: Optic,
        num_fields: int = 32,
        wavelengths: str = "all",
        num_rays: int = 12,
        distribution: str = "hexapolar",
    ):
        self.num_fields = num_fields
        fields = [(0, Hy) for Hy in be.linspace(0, 1, num_fields)]
        super().__init__(optic, fields, wavelengths, num_rays, distribution)

        self._field = be.array(fields)
        self._wavefront_error = be.array(self._rms_wavefront_error())

    def _rms_wavefront_error(self):
        """Calculate the RMS wavefront error."""
        rows = []
        for fp in self.fields:
            field = fp.coord
            cols = []
            for wp in self.wavelengths:
                wavefront_data = self.get_data(field, wp.value)
                cols.append(weighted_rms(wavefront_data, self.distribution))
            # turn this row into a backend array/tensor
            rows.append(be.stack(cols, axis=0))
        # stack all rows into the final 2D result
        return be.stack(rows, axis=0)
