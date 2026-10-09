"""System Visualization Module

This module contains the OpticalSystem class for visualizing optical systems.

Kramer Harrison, 2024
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.visualization.coloring.components import ComponentRef
from optiland.visualization.system.face_color import FaceColored
from optiland.visualization.system.lens import Lens2D, Lens3D
from optiland.visualization.system.mirror import Mirror2D, Mirror3D
from optiland.visualization.system.surface import Surface2D, Surface3D
from optiland.visualization.system.utils import transform

if TYPE_CHECKING:
    from optiland.visualization.coloring.components import ComponentColorizer
    from optiland.visualization.component_renderer import ComponentRenderer

# Registry for user-defined ComponentRenderer extensions.
# Built-in component types ("lens", "mirror", "surface") are handled via the
# internal component_registry on each OpticalSystem instance.
_CUSTOM_RENDERER_REGISTRY: dict[str, ComponentRenderer] = {}


class _CustomRendererAdapter:
    """Adapts a ComponentRenderer to the plot()-based component interface."""

    def __init__(
        self,
        renderer: ComponentRenderer,
        component_data: dict,
        projection: str,
    ) -> None:
        self._renderer = renderer
        self._component_data = component_data
        self._projection = projection

    def plot(self, ax, **kwargs):
        if self._projection == "2d":
            self._renderer.render_2d(ax, self._component_data)
        else:
            self._renderer.render_3d(ax, self._component_data)
        return {}


class OpticalSystem:
    """A class to represent an optical system for visualization. The optical
    system contains surfaces and lenses.

    Args:
        optic (Optic): The optical system to be used for plotting.
        rays (Rays): The rays interacting with the optical system.
        projection (str): The type of projection for visualization.
            Must be '2d' or '3d'.

    Attributes:
        optic (Optic): The optical system to be used for plotting.
        rays (Rays): The rays interacting with the optical system.
        projection (str): The type of projection for visualization.
            Must be '2d' or '3d'.
        components (list): A list to store the components of the optical
            system.
        component_registry (dict): A registry mapping component names to their
            respective classes for 2D and 3D projections.

    Methods:
        plot(ax):
            Identifies and plots the components of the optical system on the
                given axis (or renderer for 3D plotting).

    """

    def __init__(self, optic, rays, projection="2d"):
        self.optic = optic
        self.rays = rays
        self.projection = projection
        self.components = []  # initialize empty list of components

        if self.projection not in ["2d", "3d"]:
            raise ValueError("Invalid projection type. Must be '2d' or '3d'.")

        self.component_registry = {
            "lens": {"2d": Lens2D, "3d": Lens3D},
            "mirror": {"2d": Mirror2D, "3d": Mirror3D},
            "surface": {"2d": Surface2D, "3d": Surface3D},
        }

    @classmethod
    def register_component_renderer(
        cls,
        component_type: str,
        renderer: ComponentRenderer,
        *,
        overwrite: bool = False,
    ) -> None:
        """Register a renderer for a custom component type.

        The registered renderer is used when ``_identify_components`` adds a
        component of this type. Custom types are checked before the built-in
        registry, so this can also override existing built-in types when
        ``overwrite=True``.

        Args:
            component_type: String key identifying the component type.
            renderer: A ComponentRenderer instance.
            overwrite: Allow replacing an existing registration.

        Raises:
            ValueError: If component_type is already registered and
                overwrite is False.
        """
        if component_type in _CUSTOM_RENDERER_REGISTRY and not overwrite:
            raise ValueError(
                f"Component type '{component_type}' is already registered. "
                "Pass overwrite=True to replace it."
            )
        _CUSTOM_RENDERER_REGISTRY[component_type] = renderer

    def plot(
        self,
        ax,
        theme=None,
        projection="YZ",
        show_apertures=True,
        *,
        _component_colorizer: ComponentColorizer | None = None,
    ):
        """Plots the components of the optical system on the given
        axis (or renderer for 3D plotting).

        The private ``_component_colorizer`` is supplied by the viewers; without
        it every component keeps its default color.
        """
        self._identify_components()
        if _component_colorizer is not None:
            self._apply_component_colors(_component_colorizer)
        artists = {}
        for component in self.components:
            component_artists = component.plot(ax, theme=theme, projection=projection)
            if component_artists:
                artists.update(component_artists)
        if show_apertures and self.projection == "2d":
            aperture_artists = self._plot_apertures(ax, projection=projection)
            artists.update(aperture_artists)
        return artists

    def _identify_components(self):
        """Identifies the components of the optical system and adds them to the
        list of components.
        """
        self.components = []
        self._paraxial_path = None
        n = self.optic.surfaces.n(self.optic.primary_wavelength)  # refractive indices
        num_surf = self.optic.surfaces.num_surfaces

        lens_surfaces = []

        for k, surf in enumerate(self.optic.surfaces):
            extent = self.rays.r_extent[k]

            # Object surface at infinity: nothing to draw
            if k == 0 and surf.is_infinite:
                continue

            # Unbounded image planes have a schematic, ray-count-independent
            # marker. Explicit physical apertures remain authoritative.
            if k == num_surf - 1:
                self._add_component("surface", surf, extent, is_image_plane=True)

            # Object or paraxial surface or Abbe Lens
            elif (
                k == 0
                or surf.surface_type == "paraxial"
                or surf.surface_type == "abbe_lens"
            ):
                self._add_component("surface", surf, extent)

            # Surface is a mirror
            elif surf.interaction_model.is_reflective:
                lens_surfaces = self._add_mirror_component(
                    surf, extent, lens_surfaces, self._backing_sign(k, surf)
                )

            # Front or back surface of a lens
            elif n[k] > 1 or (n[k] == 1 and n[k - 1] > 1 and lens_surfaces):
                lens_surfaces = self._add_lens_edge_component(
                    surf, extent, n[k], lens_surfaces
                )

            # Standalone phase surface
            elif surf.interaction_model.interaction_type == "phase":
                self._add_component("surface", surf, extent)

        # add final lens, if any
        if lens_surfaces:
            self._add_component("lens", lens_surfaces)

    def _backing_sign(self, k: int, surf) -> float:
        """Sign of the mirror substrate side along the local axis of surface ``k``.

        The paraxial path is built once per identification, and only when a
        mirror with a substrate needs it.
        """
        if not surf.mirror_thickness:
            return 1.0
        if self._paraxial_path is None:
            self._paraxial_path = self.optic.surfaces.build_paraxial_path()
        return -1.0 if self._paraxial_path.axis_alignments[k] < 0 else 1.0

    def _apply_component_colors(self, colorizer: ComponentColorizer) -> None:
        """Resolve each colorable component's colors with the colorizer."""
        index_of = {id(surf): k for k, surf in enumerate(self.optic.surfaces)}
        refs_by_component = {
            component: [
                ComponentRef(
                    component.component_kind,
                    tuple(index_of[id(surf)] for surf in element),
                )
                for element in component.element_surfaces()
            ]
            for component in self.components
            if isinstance(component, FaceColored)
        }
        colorizer.prepare(
            self.optic, [ref for refs in refs_by_component.values() for ref in refs]
        )
        for component, refs in refs_by_component.items():
            component.face_colors = tuple(colorizer.color_for(ref) for ref in refs)

    def _add_mirror_component(
        self, surf, extent, lens_surfaces: list, backing_sign: float = 1.0
    ) -> list:
        """Add a standalone mirror, or close out a second-surface mirror lens.

        Returns the (possibly reset) `lens_surfaces` accumulator.
        """
        if lens_surfaces:  # Second surface mirror (lens + mirror)
            lens_surfaces.append(self._get_lens_surface(surf, extent))
            self._add_component("lens", lens_surfaces)
            return []
        self._add_component("mirror", surf, extent, backing_sign=backing_sign)
        return lens_surfaces

    def _add_lens_edge_component(
        self, surf, extent, n_k: float, lens_surfaces: list
    ) -> list:
        """Append a front or back lens surface; close out the lens on the back one.

        Returns the (possibly reset) `lens_surfaces` accumulator.
        """
        lens_surfaces.append(self._get_lens_surface(surf, extent))
        if n_k == 1:  # back surface: n drops back to 1, closing out the lens
            self._add_component("lens", lens_surfaces)
            return []
        return lens_surfaces

    def _add_component(self, component_name, *args, **kwargs):
        """Adds a component to the list of components."""
        if component_name in _CUSTOM_RENDERER_REGISTRY:
            renderer = _CUSTOM_RENDERER_REGISTRY[component_name]
            component_data = {"args": args, "projection": self.projection}
            if kwargs:
                component_data["kwargs"] = kwargs
            self.components.append(
                _CustomRendererAdapter(renderer, component_data, self.projection)
            )
            return
        if component_name in self.component_registry:
            component_class = self.component_registry[component_name][self.projection]
            self.components.append(component_class(*args, **kwargs))
            return
        raise ValueError(f"Component {component_name} not found in registry.")

    def _get_lens_surface(self, surface, *args):
        """Gets the lens surface based on the projection type."""
        surface_class = self.component_registry["surface"][self.projection]
        return surface_class(surface, *args)

    @staticmethod
    def _is_lens_surface(n, idx: int) -> bool:
        if idx > 0:
            return n[idx] > 1 or (n[idx] == 1 and n[idx - 1] > 1)
        return n[idx] > 1

    def _aperture_indicator_extent(self, surface, idx: int, n):
        """The (x_min, x_max, y_min, y_max) box for this surface's aperture
        indicator, or None if this surface shouldn't get one at all.

        Lens surfaces are skipped unless they're the stop, and non-stop
        surfaces without an aperture are skipped too.
        """
        if self._is_lens_surface(n, idx) and not surface.is_stop:
            return None
        if surface.aperture is None and not surface.is_stop:
            return None
        return self._aperture_extent(surface, idx)

    def _aperture_extent(self, surface, idx: int):
        """The (x_min, x_max, y_min, y_max) box to draw this surface's
        aperture indicator in, or None if there's nothing to draw.
        """
        if surface.aperture is not None:
            return surface.aperture.extent

        r = self._aperture_radius(surface, idx)
        if r is None:
            return None
        return -r, r, -r, r

    def _aperture_radius(self, surface, idx: int) -> float | None:
        """The isotropic radius to draw for a circular aperture indicator
        (semi-aperture, float-by-stop-size, or ray extent at the stop), or
        None if none applies.
        """
        if surface.semi_aperture is not None:
            return surface.semi_aperture
        if (
            surface.is_stop
            and self.optic.aperture is not None
            and self.optic.aperture.ap_type == "float_by_stop_size"
        ):
            return 0.5 * self.optic.aperture.value
        if surface.is_stop and self.rays is not None:
            r = be.to_numpy(self.rays.r_extent[idx]).item()
            return r if r > 0 else None
        return None

    @staticmethod
    def _local_aperture_coords(projection: str, extent: tuple):
        # Only the axis actually shown in this projection is swept between
        # its aperture bounds; the other is held at 0 (its axis-of-symmetry
        # value) rather than paired corner-to-corner, which would otherwise
        # mix in the wrong sag contribution for offset apertures.
        x_min, x_max, y_min, y_max = extent
        if projection == "XZ":
            return be.array([x_min, x_max]), be.array([0.0, 0.0])
        return be.array([0.0, 0.0]), be.array([y_min, y_max])  # YZ

    @staticmethod
    def _aperture_indicator_globals(surface, projection, x_local, y_local):
        """Sag-projected global (z, in-plane) coordinates of an aperture
        indicator's two endpoints.

        The sag is evaluated at each point (instead of assuming z=0) so the
        indicator line follows the true, possibly-tilted surface instead of
        a flat plane through the vertex. Apertures with an unbounded extent
        (e.g. an annular obstruction defined with r_max = inf) have no
        well-defined sag at their outer edge; fall back to the vertex plane
        there rather than evaluating sag() out of its domain.
        """
        finite = be.isfinite(x_local) & be.isfinite(y_local)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z_local = be.where(finite, surface.geometry.sag(x_local, y_local), 0.0)
        x_global, y_global, z_global = transform(
            x_local, y_local, z_local, surface, is_global=False
        )
        axis_vals = x_global if projection == "XZ" else y_global
        return be.to_numpy(z_global), be.to_numpy(axis_vals)

    @staticmethod
    def _draw_aperture_indicator(ax, z_global, axis_vals, facecolor: str):
        (line,) = ax.plot(z_global, axis_vals, color="black", linewidth=0.3)

        eps = 1e-6
        arrowprops = {"arrowstyle": "-|>", "facecolor": facecolor, "linewidth": 0}
        for z_val, axis_val, sign in (
            (z_global[1], axis_vals[1], 1),  # top
            (z_global[0], axis_vals[0], -1),  # bottom
        ):
            ax.annotate(
                "",
                xy=(z_val, axis_val),
                xytext=(z_val, axis_val + sign * eps),
                arrowprops=arrowprops,
            )
        return line

    def _plot_apertures(self, ax, projection="YZ"):
        if projection == "XY":
            return {}
        if projection not in ("XZ", "YZ"):
            raise ValueError("Invalid projection type. Must be 'XY', 'XZ', or 'YZ'.")

        stop_color = "black"  # arrow color for stop apertures
        aperture_color = "grey"  # arrow color for other apertures

        artists = {}
        n = self.optic.surfaces.n(self.optic.primary_wavelength)
        for idx, surface in enumerate(self.optic.surfaces):
            extent = self._aperture_indicator_extent(surface, idx, n)
            if extent is None:
                continue

            x_local, y_local = self._local_aperture_coords(projection, extent)
            z_global, axis_vals = self._aperture_indicator_globals(
                surface, projection, x_local, y_local
            )

            facecolor = stop_color if surface.is_stop else aperture_color
            line = self._draw_aperture_indicator(ax, z_global, axis_vals, facecolor)
            artists[line] = surface

        return artists
