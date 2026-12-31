"""Incident Angle vs. Height Plot Analysis

This module provides classes for analyzing the incident angle versus image height
for optical systems, across both pupil and field.

Original concept by BuergiR, 2025
Implemented in Optiland by Kramer Harrison, 2025
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

import optiland.backend as be
from optiland.rays import RealRays
from optiland.utils import resolve_wavelength

from .base import BaseAnalysis

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class _AngleVsHeightPlotSpec:
    """Everything needed to render one angle-vs-height plot, besides the axes."""

    plot_data_list: list
    axis: int
    optic_name: str
    plot_style: str
    title: str | None
    color_label: str
    cmap: str | Colormap


def _compose_title(title: str | None, optic_name: str, legend_labels: list[str]) -> str:
    base_title = " - ".join(str(part) for part in (title, optic_name) if part)
    full_title = f"{base_title}\n" if base_title else ""
    return full_title + ", ".join(legend_labels)


def _add_angle_vs_height_line(
    ax: Axes, spec: _AngleVsHeightPlotSpec, norm, series: tuple
):
    """Add one (height, angle) trace as a scan-range-colored LineCollection."""
    height, angle_deg, scan_range, _ = series
    points = np.array([height, angle_deg]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    lc = LineCollection(segments, cmap=spec.cmap, norm=norm, linestyle=spec.plot_style)
    lc.set_array(scan_range)
    lc.set_linewidth(3)
    return ax.add_collection(lc)


def _plot_angle_vs_height(plot_spec: _AngleVsHeightPlotSpec, ax: Axes) -> None:
    """Helper function to generate a consistent angle vs. image
    height plot on a given axis.

    Args:
        plot_spec: The data and styling for the plot.
        ax (matplotlib.axes.Axes): The axes object to plot on.
    """
    norm = plt.Normalize(-1, 1)
    line = None
    for series in plot_spec.plot_data_list:
        line = _add_angle_vs_height_line(ax, plot_spec, norm, series)

    full_title = _compose_title(
        plot_spec.title,
        plot_spec.optic_name,
        [p[3] for p in plot_spec.plot_data_list],
    )

    fig = ax.get_figure()
    axis_suffix = " (x-axis)" if plot_spec.axis == 0 else ""
    fig.suptitle("Incident Angle vs Image Height" + axis_suffix)
    ax.set_title(full_title, fontsize=10)
    ax.set_xlabel("Image Height in Millimeters")
    ax.set_ylabel("Incident Angle in Degrees")
    cbar = fig.colorbar(line, ax=ax, label=plot_spec.color_label)
    cbar.set_label(plot_spec.color_label, labelpad=15)
    ax.grid(alpha=0.25)
    ax.autoscale_view()


def _fixed_pair(scan_range, fixed: tuple) -> tuple:
    """Builds two constant coordinate arrays shaped like ``scan_range``.

    Args:
        scan_range: The scanned coordinate values.
        fixed: The (x, y) values held constant.

    Returns:
        tuple: The constant x and y coordinate arrays.
    """
    return tuple(
        be.full_like(scan_range, value)
        if be.size(scan_range) > 0
        else be.array([value])
        for value in fixed
    )


def _varying_pair(scan_range, axis: int) -> tuple:
    """Places ``scan_range`` on the given axis and zeros on the other.

    Args:
        scan_range: The scanned coordinate values.
        axis: 0 to scan x, 1 to scan y.

    Returns:
        tuple: The (x, y) coordinate arrays.
    """
    coords = (scan_range, be.zeros_like(scan_range))
    return coords if axis == 0 else coords[::-1]


class BaseAngleVsHeightAnalysis(BaseAnalysis, abc.ABC):
    """Abstract base class for Angle vs. Height analysis routines.

    This class provides the common framework for generating angle vs. height
    data using the optic's trace_generic method, and abstract methods for
    defining how the tracing coordinates vary. Heights and angles are measured
    in the local coordinate system of the chosen surface: the height along its
    x or y axis, the angle from its z axis. The angle is that of the ray before
    the surface refracts or reflects it.

    Args:
        optic (Optic): The optic object to analyze.
        surface_idx (int, optional): Index of the surface at which the angle and
            height are measured. Defaults to -1 (last surface).
        axis (int, optional): Specifies the axis for measurement. 0 for x-axis,
            1 for y-axis. Defaults to 1 (y-axis).
        wavelength (str or float, optional): A single wavelength in microns.
            Defaults to 'primary'.
        num_points (int, optional): The number of points used for the plot.
            Defaults to 128.

    Attributes:
        optic (Optic): The optic object being analyzed.
        surface_idx (int): Index of the surface for measurements.
        axis (int): Axis for measurement (0 for x, 1 for y).
        wavelengths (list): The wavelengths being analyzed (handled by BaseAnalysis).
        num_points (int): The number of points generated for the analysis.
        data (dict): The generated data for the analysis. Structure depends on
            subclass.
    """

    def __init__(
        self,
        optic,
        surface_idx: int = -1,
        axis: int = 1,
        wavelength: str | float = "primary",
        num_points: int = 128,
    ):
        self.surface_idx = surface_idx
        self.axis = axis
        self.num_points = num_points

        # The resolved wavelength is passed as a list to the parent constructor
        super().__init__(optic, wavelengths=[resolve_wavelength(optic, wavelength)])

    def _build_trace_coordinates(
        self, scan_range, fixed: tuple, scans_pupil: bool
    ) -> tuple:
        """Builds the trace coordinates for a scan of one coordinate set.

        Args:
            scan_range (numpy.ndarray): The linearly spaced scan values.
            fixed (tuple): The (x, y) coordinates held constant.
            scans_pupil (bool): True if the pupil coordinates are scanned (field
                fixed), False if the field coordinates are scanned (pupil fixed).

        Returns:
            tuple: (Hx, Hy, Px, Py, label_prefix_str) for trace_generic.
        """
        const = _fixed_pair(scan_range, fixed)
        scanned = _varying_pair(scan_range, self.axis)
        if scans_pupil:
            return (*const, *scanned, "Field")
        return (*scanned, *const, "Pupil")

    @abc.abstractmethod
    def _get_trace_coordinates(self, scan_range):
        """Abstract method to define the Hx, Hy, Px, Py coordinates for tracing.

        This method must be implemented by subclasses to specify how the rays
        are generated for the trace_generic method.

        Args:
            scan_range (numpy.ndarray): The linearly spaced array defining
                the range of varying coordinates.

        Returns:
            tuple: A tuple containing (Hx, Hy, Px, Py, coord_label).
                Hx, Hy, Px, Py should be backend arrays ready for trace_generic.
                coord_label is either "Pupil" or "Field" and represents which
                coordinates are fixed during the scan.
        """
        pass  # pragma: no cover

    def _incident_rays(self) -> RealRays:
        """Return the rays of the last trace as they arrive at the chosen surface.

        A surface records the rays after it has refracted or reflected them.
        So the rays are taken from the surface before and propagated.

        Returns:
            The rays, in the local coordinate system of the chosen surface.
        """
        surface = self.optic.surfaces[self.surface_idx]
        previous = surface.previous_surface
        start = surface if previous is None else previous
        rays = RealRays(
            x=start.x,
            y=start.y,
            z=start.z,
            L=start.L,
            M=start.M,
            N=start.N,
            intensity=start.intensity,
            wavelength=be.full_like(start.x, self.wavelengths[0].value),
        )
        surface.geometry.localize(rays)
        if previous is not None:
            medium = surface.material_pre
            medium.propagation_model.propagate_to_surface(rays, surface)
        return rays

    def _generate_data(self):
        """Generates the incident angle vs. image height data using trace_generic.

        This method is common for all subclasses and orchestrates the ray tracing
        based on the coordinates provided by _get_trace_coordinates.

        Returns:
            dict: A dictionary containing the generated data.
                Keys are (fixed_param_1, fixed_param_2, wavelength_value) tuples,
                values are dictionaries with 'height' and 'angle' numpy arrays.
        """
        data = {}
        scan_range = be.linspace(start=-1, stop=1, num=self.num_points)

        Hx, Hy, Px, Py, coord_label = self._get_trace_coordinates(scan_range)

        Hx = be.atleast_1d(Hx)
        Hy = be.atleast_1d(Hy)
        Px = be.atleast_1d(Px)
        Py = be.atleast_1d(Py)

        # Use the first and only wavelength
        wavelength_value = self.wavelengths[0].value

        self.optic.trace_generic(
            Hx=Hx, Hy=Hy, Px=Px, Py=Py, wavelength=wavelength_value
        )

        rays = self._incident_rays()
        if self.axis == 1:  # Y-direction measurement
            incident_dir_cosines = rays.M
            height = rays.y
        else:  # X-direction measurement
            incident_dir_cosines = rays.L
            height = rays.x

        angle_rad = be.arcsin(incident_dir_cosines)

        if coord_label == "Pupil":  # means pupil is fixed and field is scanned
            fixed_param_key = (
                Px[0].item() if be.size(Px) > 0 else 0,
                Py[0].item() if be.size(Py) > 0 else 0,
                float(wavelength_value),
            )
        elif coord_label == "Field":  # means field is fixed and pupil is scanned
            fixed_param_key = (
                Hx[0].item() if be.size(Hx) > 0 else 0,
                Hy[0].item() if be.size(Hy) > 0 else 0,
                float(wavelength_value),
            )
        else:
            raise ValueError("Coord. label must be 'Pupil' or 'Field'.")

        data[fixed_param_key] = {
            "height": be.to_numpy(height),
            "angle": be.to_numpy(angle_rad),
            "fixed_coordinates": coord_label,
            "scan_range": be.to_numpy(scan_range),
        }
        return data

    @staticmethod
    def _prepare_axes(
        fig_to_plot_on: Figure | None, figsize: tuple[float, float]
    ) -> tuple[Figure, Axes, bool]:
        is_gui_embedding = fig_to_plot_on is not None
        if is_gui_embedding:
            current_fig = fig_to_plot_on
            current_fig.clear()
            ax = current_fig.add_subplot(111)
        else:
            current_fig, ax = plt.subplots(figsize=figsize)
        return current_fig, ax, is_gui_embedding

    @staticmethod
    def _draw_no_data_message(ax: Axes) -> None:
        ax.text(
            0.5,
            0.5,
            "Error: Data could not be generated.",
            ha="center",
            va="center",
            color="red",
        )

    def _color_label(self, fixed_coords_type: str) -> str:
        """The colorbar label for what is being scanned."""
        if fixed_coords_type == "Pupil":  # Pupil is fixed, Field is scanned
            kind, coord = "Field", "Hx" if self.axis == 0 else "Hy"
        else:  # Field is fixed, Pupil is scanned
            kind, coord = "Pupil", "Px" if self.axis == 0 else "Py"
        return f"Normalized {kind} Coordinate ({coord})"

    @staticmethod
    def _legend_label(fixed_coords: str, fixed_p1, fixed_p2, wavelength) -> str:
        prefix1, prefix2 = ("Px", "Py") if fixed_coords == "Pupil" else ("Hx", "Hy")
        return (
            f"{prefix1}={np.round(fixed_p1, 4).item()} "
            f"{prefix2}={np.round(fixed_p2, 4).item()}, "
            f"{np.round(wavelength, 4).item()} µm"
        )

    def _build_plot_data_list(self) -> list[tuple]:
        """Reshape the generated data into the tuples `_plot_angle_vs_height` needs."""
        plot_data_list = []
        for (fixed_p1, fixed_p2, wavelength), plot_data in self.data.items():
            fixed_p1 = be.to_numpy(fixed_p1)
            fixed_p2 = be.to_numpy(fixed_p2)
            wavelength = be.to_numpy(wavelength)
            legend_label = self._legend_label(
                plot_data["fixed_coordinates"], fixed_p1, fixed_p2, wavelength
            )
            plot_data_list.append(
                (
                    plot_data["height"],
                    np.rad2deg(plot_data["angle"]),
                    plot_data["scan_range"],
                    legend_label,
                )
            )
        return plot_data_list

    @staticmethod
    def _finalize_figure(
        current_fig: Figure, is_gui_embedding: bool, show: bool
    ) -> None:
        if is_gui_embedding and hasattr(current_fig, "canvas"):
            current_fig.canvas.draw_idle()
        if show and not is_gui_embedding:
            plt.show()

    def view(
        self,
        fig_to_plot_on: Figure = None,
        figsize: tuple[float, float] = (8, 5.5),
        title: str = None,
        cmap: str | Colormap = "viridis",
        line_style: str = "-",
        *,
        show: bool = True,
    ) -> tuple[plt.Figure, Axes]:
        """Displays a plot of the incident angle vs. image height analysis.

        Args:
            fig_to_plot_on (matplotlib.figure.Figure, optional): A figure object
                to plot on. If None, a new figure is created. Defaults to None.
            figsize (tuple, optional): The size of the figure.
                Defaults to (8, 5.5).
            title (str, optional): An optional subtitle to be added to the plot.
                If None, lens name is used.
            cmap (str, optional): The colormap for the plot line.
                Defaults to 'viridis'.
            line_style (str, optional): Matplotlib plot style. Defaults to '-'.
            show (bool): If True (default), calls plt.show(). Set False for
                headless use.

        Returns:
            tuple: A tuple containing the figure and axes objects used for plotting.
        """
        current_fig, ax, is_gui_embedding = self._prepare_axes(fig_to_plot_on, figsize)

        if not self.data:
            self._draw_no_data_message(ax)
            if is_gui_embedding:
                current_fig.canvas.draw_idle()
            return ax

        first_item_data = next(iter(self.data.values()))
        color_label = self._color_label(first_item_data["fixed_coordinates"])

        _plot_angle_vs_height(
            _AngleVsHeightPlotSpec(
                plot_data_list=self._build_plot_data_list(),
                axis=self.axis,
                optic_name=self.optic.name,
                plot_style=line_style,
                title=title,
                color_label=color_label,
                cmap=cmap,
            ),
            ax=ax,
        )

        current_fig.tight_layout()
        self._finalize_figure(current_fig, is_gui_embedding, show)
        return current_fig, ax


class PupilIncidentAngleVsHeight(BaseAngleVsHeightAnalysis):
    """Represents an analysis of incident angle vs. image height by varying
    through all pupil coordinates (Px, Py) for a given image field point.

    This analysis is useful for testing the telecentricity of a lens after
    a point light source (object).

    Args:
        optic (Optic): The optic object to analyze.
        surface_idx (int, optional): Index of the surface at which the angle and
            height are measured. Defaults to -1 (last surface).
        axis (int, optional): Specifies the axis for measurement. 0 for x-axis,
            1 for y-axis. Defaults to 1 (y-axis).
        wavelength (str or float, optional): A single wavelength in microns.
            Defaults to 'primary'.
        field (tuple, optional): A single relative image field point (Hx, Hy).
            Defaults to (0, 0).
        num_points (int, optional): The number of points used for the plot.
            Defaults to 128.

    Attributes:
        optic (Optic): The optic object being analyzed.
        surface_idx (int): Index of the surface for measurements.
        axis (int): Axis for measurement (0 for x, 1 for y).
        field (tuple): The relative image field point (fixed for tracing).
        num_points (int): The number of points generated for the analysis.
        data (dict): The generated data for the analysis, structured as:
            {(Hx_fixed, Hy_fixed, wavelength_value):
            {'height': np.ndarray, 'angle': np.ndarray}}
    """

    def __init__(
        self,
        optic,
        surface_idx: int = -1,
        axis: int = 1,
        wavelength: str | float = "primary",
        field: tuple = (0, 0),
        num_points: int = 128,
    ):
        self.field = field
        super().__init__(optic, surface_idx, axis, wavelength, num_points)

    def _get_trace_coordinates(self, scan_range):
        """Defines how pupil coordinates (Px, Py) vary while field (Hx, Hy) is fixed.

        Args:
            scan_range (numpy.ndarray): The linearly spaced array for varying
                pupil coordinates.

        Returns:
            tuple: (Hx, Hy, Px, Py, label_prefix_str) for trace_generic.
        """
        return self._build_trace_coordinates(scan_range, self.field, True)


class FieldIncidentAngleVsHeight(BaseAngleVsHeightAnalysis):
    """Represents an analysis of incident angle vs. image height by varying
    through all image field coordinates (Hx, Hy) for a given pupil field point.

    This analysis is useful for testing the telecentricity of a scan lens with
    a scan mirror at the entrance pupil. Note: Uses trace_generic(), which is
    slower than trace().

    Args:
        optic (Optic): The optic object to analyze.
        surface_idx (int, optional): Index of the surface at which the angle and
            height are measured. Defaults to -1 (last surface).
        axis (int, optional): Specifies the axis for measurement. 0 for x-axis,
            1 for y-axis. Defaults to 1 (y-axis).
        wavelength (str or float, optional): A single wavelength in microns.
            Defaults to 'primary'.
        pupil (tuple, optional): A single pupil field point (Px, Py).
            Defaults to (0, 0).
        num_points (int, optional): The number of points displayed on the plot.
            Defaults to 128.

    Attributes:
        optic (Optic): The optic object being analyzed.
        surface_idx (int): Index of the surface for measurements.
        axis (int): Axis for measurement (0 for x, 1 for y).
        pupil (tuple): The pupil field point (fixed for tracing).
        num_points (int): The number of points generated for the analysis.
        data (dict): The generated data for the analysis, structured as
            ``{(Px_fixed, Py_fixed, wavelength_value): {'height': np.ndarray,
            'angle': np.ndarray}}``.
    """

    def __init__(
        self,
        optic,
        surface_idx: int = -1,
        axis: int = 1,
        wavelength: str | float = "primary",
        pupil: tuple = (0, 0),
        num_points: int = 128,
    ):
        self.pupil = pupil
        super().__init__(optic, surface_idx, axis, wavelength, num_points)

    def _get_trace_coordinates(self, scan_range):
        """Defines how field coordinates (Hx, Hy) vary while pupil (Px, Py) is fixed.

        Args:
            scan_range (numpy.ndarray): The linearly spaced array for varying
                field coordinates.

        Returns:
            tuple: (Hx, Hy, Px, Py, label_prefix_str) for trace_generic.
        """
        return self._build_trace_coordinates(scan_range, self.pupil, False)
