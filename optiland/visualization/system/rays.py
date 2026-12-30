"""Rays Visualization Module

This module contains classes for visualizing rays in an optical system.

Kramer Harrison, 2024
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.utils import resolve_fields, resolve_wavelengths
from optiland.visualization import _vtk as vtk
from optiland.visualization.coloring.rays import RayBundleRef, TracedRays
from optiland.visualization.system.ray_bundle import RayBundle
from optiland.visualization.system.ray_path import (
    curved_segments,
    neutral_reference_mask,
    physical_ray_path,
    splice_curved_segments,
)
from optiland.visualization.system.utils import transform

if TYPE_CHECKING:
    from optiland.visualization.coloring.rays import RayColorizer


def _ray_color(ray_colors: np.ndarray | None, index: int):
    """RGBA override of one ray, or None for the default color."""
    if ray_colors is None or np.isnan(ray_colors[index]).any():
        return None
    return tuple(ray_colors[index])


class Rays2D:
    """A class to represent and visualize 2D rays in an optical system.

    Args:
        optic (Optic): The optical system to be visualized.

    Attributes:
        optic (Optic): The optical system containing surfaces and fields.
        x (be.ndarray): X-coordinates of the rays.
        y (be.ndarray): Y-coordinates of the rays.
        z (be.ndarray): Z-coordinates of the rays.
        i (be.ndarray): Intensities of the rays.
        x_extent (be.ndarray): Extents of the x-coordinates for each surface.
        y_extent (be.ndarray): Extents of the y-coordinates for each surface.
        r_extent (be.ndarray): Extents of the radii for each surface.

    Methods:
        plot(ax, fields='all', wavelengths='primary', num_rays=3,
             distribution='line_y'):

    """

    def __init__(self, optic):
        self.optic = optic
        self.x = None
        self.y = None
        self.z = None
        self.i = None
        self.wavelength = None

        n = optic.surfaces.num_surfaces
        self.r_extent = be.zeros(n)

    def plot(
        self,
        ax,
        fields="all",
        wavelengths="primary",
        num_rays=3,
        distribution="line_y",
        reference=None,
        theme=None,
        projection="YZ",
        hide_vignetted=False,
        *,
        _ray_colorizer: RayColorizer | None = None,
    ):
        """Plots the rays for the given fields and wavelengths.

        Args:
            ax: The matplotlib axis to plot on.
            fields: The fields at which to trace the rays. Default is 'all'.
            wavelengths: The wavelengths at which to trace the rays.
                Default is 'primary'.
            num_rays: The number of rays to trace for each field and
                wavelength. Default is 3.
            distribution: The distribution of the rays. Default is 'line_y'.
            reference (str, optional): The reference rays to plot. Options
                include "chief" and "marginal". Defaults to None.
            theme (Theme, optional): The theme to apply. Defaults to None.
            hide_vignetted (bool, optional): If True, rays that vignette at any
                surface are not shown. Defaults to False.
            _ray_colorizer (RayColorizer, optional): Private; per-ray color
                strategy supplied by the viewers. Defaults to None.

        """
        # Visualization ignores weights; extract coords and values directly
        field_points = resolve_fields(self.optic, fields)
        wl_points = resolve_wavelengths(self.optic, wavelengths)
        fields_coords = [fp.coord for fp in field_points]
        wavelengths_vals = [wp.value for wp in wl_points]

        self.r_extent = be.zeros(self.optic.surfaces.num_surfaces)
        artists = {}

        for i, field in enumerate(fields_coords):
            for j, wavelength in enumerate(wavelengths_vals):
                # if only one field, use different colors for each wavelength
                color_idx = i if len(fields_coords) > 1 else j

                if distribution is None:
                    # trace only for surface extents
                    self._trace(field, wavelength, num_rays, "line_y")
                else:
                    # trace rays and plot lines
                    self._trace(field, wavelength, num_rays, distribution)
                    artists.update(
                        self._plot_lines(
                            ax,
                            color_idx,
                            field,
                            theme=theme,
                            projection=projection,
                            hide_vignetted=hide_vignetted,
                            ray_colors=self._ray_colors(
                                _ray_colorizer,
                                (i, j),
                                (field, wavelength),
                                (len(fields_coords), len(wavelengths_vals)),
                                is_reference=False,
                            ),
                        )
                    )

                # trace reference rays and plot lines
                if reference is not None:
                    self._trace_reference(field, wavelength, reference)
                    artists.update(
                        self._plot_lines(
                            ax,
                            color_idx,
                            field,
                            linewidth=1.5,
                            theme=theme,
                            projection=projection,
                            hide_vignetted=hide_vignetted,
                            ray_colors=self._ray_colors(
                                _ray_colorizer,
                                (i, j),
                                (field, wavelength),
                                (len(fields_coords), len(wavelengths_vals)),
                                is_reference=True,
                            ),
                        )
                    )
        return artists

    def _process_traced_rays(self):
        """Processes the traced rays and updates the surface extents."""
        self.x = self.optic.surfaces.x
        self.y = self.optic.surfaces.y
        self.z = self.optic.surfaces.z
        self.i = self.optic.surfaces.intensity

        # update surface extents
        self._update_surface_extents()

    def _trace(self, field, wavelength, num_rays, distribution):
        """Traces rays through the optical system and updates the surface extents.

        Args:
            field (tuple): The field coordinates for the ray tracing.
            wavelength (float): The wavelength of the rays.
            num_rays (int): The number of rays to trace.
            distribution (str): The distribution pattern of the rays.

        Returns:
            None

        """
        self.optic.trace(*field, wavelength, num_rays, distribution)
        self.wavelength = wavelength
        self._process_traced_rays()

    def _trace_reference(self, field, wavelength, reference):
        """Traces reference rays through the optical system.

        Args:
            field (tuple): The field coordinates for the ray tracing.
            wavelength (float): The wavelength of the rays.
            reference (str): The type of reference rays to trace.

        Returns:
            None

        """
        if reference == "chief":
            self.optic.trace_generic(*field, Px=0, Py=0, wavelength=wavelength)
        elif reference == "marginal":
            self.optic.trace_generic(*field, Px=0, Py=1, wavelength=wavelength)
        else:
            raise ValueError(f"Invalid ray reference type: {reference}")

        self.wavelength = wavelength
        self._process_traced_rays()

    def _ray_colors(self, colorizer, indices, bundle, counts, *, is_reference):
        """Per-ray RGBA colors of the bundle just traced, or None for defaults.

        Args:
            colorizer (RayColorizer | None): Strategy to query.
            indices (tuple[int, int]): Field and wavelength index of the bundle.
            bundle (tuple): Field coordinates and wavelength of the bundle.
            counts (tuple[int, int]): Number of drawn fields and wavelengths.
            is_reference (bool): True if the bundle holds reference rays.

        Returns:
            np.ndarray | None: Array of shape ``(num_rays, 4)``, or None.
        """
        if colorizer is None:
            return None
        (field_index, wavelength_index), (field, wavelength) = indices, bundle
        ref = RayBundleRef(
            field_index=field_index,
            field=tuple(float(be.to_numpy(c)) for c in field),
            wavelength_index=wavelength_index,
            wavelength=float(be.to_numpy(wavelength)),
            num_fields=counts[0],
            num_wavelengths=counts[1],
            is_reference=is_reference,
        )
        colors = colorizer.ray_colors(ref, self._traced_rays())
        if colors is None:
            return None
        colors = np.asarray(colors, dtype=float)
        expected = (self.z.shape[1], 4)
        if colors.shape != expected:
            raise ValueError(
                f"RayColorizer returned colors of shape {colors.shape}; "
                f"expected {expected}"
            )
        return colors

    def _traced_rays(self) -> TracedRays:
        """NumPy snapshot of the bundle just traced."""
        opds = [surf.opd for surf in self.optic.surfaces if be.size(surf.opd) > 0]
        return TracedRays(
            x=np.array(be.to_numpy(self.x)),
            y=np.array(be.to_numpy(self.y)),
            z=np.array(be.to_numpy(self.z)),
            intensity=np.array(be.to_numpy(self.i)),
            opd=np.array(be.to_numpy(be.stack(opds))) if opds else None,
        )

    def _update_surface_extents(self):
        """Updates the extents of the surfaces in the optic's surface group."""
        r_extent_new = be.copy(be.zeros_like(self.r_extent))
        alive_before = be.ones_like(self.i[0]) > 0
        for i, surf in enumerate(self.optic.surfaces):
            x_surf = self.x[i]
            y_surf = self.y[i]
            z_surf = self.z[i]

            finite_points = (
                be.isfinite(x_surf) & be.isfinite(y_surf) & be.isfinite(z_surf)
            )
            # Replace invalid inputs before rotating them, avoiding inf * 0
            # warnings. The validity mask still excludes these placeholder hits.
            x, y, _ = transform(
                be.where(finite_points, x_surf, 0.0),
                be.where(finite_points, y_surf, 0.0),
                be.where(finite_points, z_surf, 0.0),
                surf,
                is_global=True,
            )

            radius = be.hypot(x, y)
            # Retain the incident hit at the first blocking surface, but never
            # use an already-extinguished ray's later mathematical coordinates.
            valid = (
                alive_before
                & finite_points
                & be.isfinite(self.i[i])
                & (self.i[i] >= 0)
                & be.isfinite(radius)
            )
            if be.size(radius):
                r_extent_new[i] = be.max(be.where(valid, radius, 0.0))
            alive_before = alive_before & be.isfinite(self.i[i]) & (self.i[i] > 0)
        self.r_extent = be.fmax(self.r_extent, r_extent_new)

    def _plot_lines(
        self,
        ax,
        color_idx,
        field,
        linewidth=1,
        theme=None,
        projection="YZ",
        hide_vignetted=False,
        ray_colors=None,
    ):
        """Plots multiple lines on the given axis.

        This method iterates through the rays stored in the object's attributes
        (self.x, self.y, self.z, self.i) and plots each valid ray on the
        provided axis. Rays that are outside the aperture (where self.i == 0)
        are excluded from the plot.

        Args:
            ax (matplotlib.axes.Axes): The axis on which to plot the lines.
            color_idx (int): The index used to determine the color of the
                lines.
            field (tuple): The field coordinates for the ray.
            linewidth (float): The width of the line.
            theme (Theme, optional): The theme to apply. Defaults to None.
            projection (str, optional): The projection plane. Must be 'XY',
                'XZ', or 'YZ'. Defaults to 'YZ'.
            ray_colors (np.ndarray, optional): RGBA per ray, overriding the
                bundle color where finite. Defaults to None.


        Returns:
            None

        """
        artists = {}
        bundle_id = f"bundle_{color_idx}"
        for index, path in self._iter_indexed_paths(hide_vignetted):
            xk, yk, zk = path.T
            artist, ray_bundle = self._plot_single_line(
                ax,
                xk,
                yk,
                zk,
                color_idx,
                field,
                linewidth,
                theme=theme,
                projection=projection,
                ray_color=_ray_color(ray_colors, index),
            )
            ray_bundle.bundle_id = bundle_id
            artists[artist] = ray_bundle
        return artists

    def _iter_physical_paths(self, hide_vignetted=False):
        """Yield shared 3D polylines for both display backends."""
        for _, path in self._iter_indexed_paths(hide_vignetted):
            yield path

    def _iter_indexed_paths(self, hide_vignetted=False):
        """Yield ``(ray_index, polyline)`` for each ray with a visible path."""
        surfaces = list(self.optic.surfaces)
        neutral = neutral_reference_mask(surfaces)
        segments = curved_segments(surfaces, self.wavelength)
        x, y, z, intensity = (
            be.to_numpy(values) for values in (self.x, self.y, self.z, self.i)
        )
        for index in range(z.shape[1]):
            points, ray_intensity, ray_neutral = splice_curved_segments(
                np.column_stack((x[:, index], y[:, index], z[:, index])),
                intensity[:, index],
                neutral,
                segments,
                index,
            )
            path = physical_ray_path(
                points, ray_intensity, ray_neutral, hide_vignetted=hide_vignetted
            )
            if len(path):
                yield index, path

    def _plot_single_line(
        self,
        ax,
        x,
        y,
        z,
        color_idx,
        field,
        linewidth=1,
        theme=None,
        projection="YZ",
        ray_color=None,
    ):
        """Plots a single line on the given axes.

        Args:
            ax (matplotlib.axes.Axes): The axes on which to plot the line.
            x (array-like): The x-coordinates of the line.
            y (array-like): The y-coordinates of the line.
            z (array-like): The z-coordinates of the line.
            color_idx (int): The index for the color to use for the line.
            field (tuple): The field coordinates for the ray.
            linewidth (float): The width of the line. Default is 1.
            theme (Theme, optional): The theme to apply. Defaults to None.
            projection (str, optional): The projection plane. Must be 'XY',
                'XZ', or 'YZ'. Defaults to 'YZ'.
            ray_color (tuple, optional): RGBA overriding the bundle color.

        Returns:
            None

        """
        if ray_color is not None:
            color = ray_color
        elif theme:
            ray_cycle = theme.parameters.get("ray_cycle")
            color = ray_cycle[color_idx % len(ray_cycle)]
        else:
            color = f"C{color_idx}"

        if projection == "XY":
            (line,) = ax.plot(x, y, color=color, linewidth=linewidth)
        elif projection == "XZ":
            (line,) = ax.plot(z, x, color=color, linewidth=linewidth)
        else:  # YZ
            (line,) = ax.plot(z, y, color=color, linewidth=linewidth)
        return line, RayBundle(x, y, z, field)


class Rays3D(Rays2D):
    """A class to represent 3D rays for visualization using VTK.
    Inherits from Rays2D and extends functionality to 3D.

    Methods:
        plot(ax, fields='all', wavelengths='primary', num_rays=3,
             distribution='line_y'):

    Args:
        optic: The optical system to be visualized.

    """

    def plot(
        self,
        ax,
        fields="all",
        wavelengths="primary",
        num_rays=3,
        distribution="line_y",
        reference=None,
        theme=None,
        hide_vignetted=False,
        *,
        _ray_colorizer: RayColorizer | None = None,
    ):
        """Plots the rays for the given fields and wavelengths.

        Args:
            ax: The matplotlib axis to plot on.
            fields: The fields at which to trace the rays. Default is 'all'.
            wavelengths: The wavelengths at which to trace the rays.
                Default is 'primary'.
            num_rays: The number of rays to trace for each field and
                wavelength. Default is 3.
            distribution: The distribution of the rays. Default is 'line_y'.
            reference (str, optional): The reference rays to plot. Options
                include "chief" and "marginal". Defaults to None.
            theme (Theme, optional): The theme to apply. Defaults to None.
            hide_vignetted (bool, optional): If True, rays that vignette at any
                surface are not shown. Defaults to False.
            _ray_colorizer (RayColorizer, optional): Private; per-ray color
                strategy supplied by the viewers. Defaults to None.

        """
        # Visualization ignores weights; extract coords and values directly
        field_points = resolve_fields(self.optic, fields)
        wl_points = resolve_wavelengths(self.optic, wavelengths)
        fields_coords = [fp.coord for fp in field_points]
        wavelengths_vals = [wp.value for wp in wl_points]

        self.r_extent = be.zeros(self.optic.surfaces.num_surfaces)
        for i, field in enumerate(fields_coords):
            for j, wavelength in enumerate(wavelengths_vals):
                # if only one field, use different colors for each wavelength
                color_idx = i if len(fields_coords) > 1 else j

                if distribution is None:
                    # trace only for surface extents
                    self._trace(field, wavelength, num_rays, "line_y")
                else:
                    # trace rays and plot lines
                    self._trace(field, wavelength, num_rays, distribution)
                    self._plot_lines(
                        ax,
                        color_idx,
                        field,
                        theme=theme,
                        hide_vignetted=hide_vignetted,
                        ray_colors=self._ray_colors(
                            _ray_colorizer,
                            (i, j),
                            (field, wavelength),
                            (len(fields_coords), len(wavelengths_vals)),
                            is_reference=False,
                        ),
                    )

                # trace reference rays and plot lines
                if reference is not None:
                    self._trace_reference(field, wavelength, reference)
                    self._plot_lines(
                        ax,
                        color_idx,
                        field,
                        linewidth=1.5,
                        theme=theme,
                        hide_vignetted=hide_vignetted,
                        ray_colors=self._ray_colors(
                            _ray_colorizer,
                            (i, j),
                            (field, wavelength),
                            (len(fields_coords), len(wavelengths_vals)),
                            is_reference=True,
                        ),
                    )

    def __init__(self, optic):
        super().__init__(optic)

        # matplotlib default colors converted to RGB
        self._rgb_colors = [
            (0.122, 0.467, 0.706),
            (1.000, 0.498, 0.055),
            (0.173, 0.627, 0.173),
            (0.839, 0.153, 0.157),
            (0.580, 0.404, 0.741),
            (0.549, 0.337, 0.294),
            (0.890, 0.467, 0.761),
            (0.498, 0.498, 0.498),
            (0.737, 0.741, 0.133),
            (0.090, 0.745, 0.812),
        ]

    def _plot_lines(
        self,
        ax,
        color_idx,
        field,
        linewidth=1,
        theme=None,
        hide_vignetted=False,
        ray_colors=None,
    ):
        for index, path in self._iter_indexed_paths(hide_vignetted):
            xk, yk, zk = path.T
            self._plot_single_line(
                ax,
                xk,
                yk,
                zk,
                color_idx,
                field,
                linewidth,
                theme=theme,
                ray_color=_ray_color(ray_colors, index),
            )

    def _plot_single_line(
        self,
        renderer,
        x,
        y,
        z,
        color_idx,
        field,
        linewidth=1,
        theme=None,
        ray_color=None,
    ):
        """Plots a single line in 3D space using VTK with the specified
        coordinates and color index.

        Args:
            renderer (vtkRenderer): The VTK renderer to add the line actor to.
            x (list of float): The x-coordinates of the line.
            y (list of float): The y-coordinates of the line.
            z (list of float): The z-coordinates of the line.
            color_idx (int): The index of the color to use from the
                _rgb_colors list.
            field (tuple): The field coordinates for the ray.
            linewidth (float): The width of the line. Default is 1.
            theme (Theme, optional): The theme to apply. Defaults to None.
            ray_color (tuple, optional): RGBA overriding the bundle color; alpha
                is ignored.

        """
        if ray_color is not None:
            color = ray_color[:3]
        elif theme:
            from matplotlib.colors import to_rgb

            ray_cycle = theme.parameters.get("ray_cycle")
            color = to_rgb(ray_cycle[color_idx % len(ray_cycle)])
        else:
            color = self._rgb_colors[color_idx % 10]

        for k in range(1, len(x)):
            if np.isnan(x[k - 1]) or np.isnan(x[k]):
                continue

            p0 = [x[k - 1], y[k - 1], z[k - 1]]
            p1 = [x[k], y[k], z[k]]

            line_source = vtk.vtkLineSource()
            line_source.SetPoint1(p0)
            line_source.SetPoint2(p1)

            line_mapper = vtk.vtkPolyDataMapper()
            line_mapper.SetInputConnection(line_source.GetOutputPort())
            line_actor = vtk.vtkActor()
            line_actor.SetMapper(line_mapper)
            line_actor.GetProperty().SetLineWidth(linewidth)
            line_actor.GetProperty().SetColor(color)

            renderer.AddActor(line_actor)
