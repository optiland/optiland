"""NSQViewer2D -- 2D matplotlib visualization for NSQ scenes.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.nonsequential.visualization._viewer_common import (
    _RendererRegistryMixin,
)
from optiland.visualization.base import BaseViewer2D

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from optiland.nonsequential.tracer import SimulationResult


class NSQViewer2D(_RendererRegistryMixin, BaseViewer2D):
    """2D cross-section viewer for non-sequential scenes.

    Renders compound components, sources (as markers), and detectors onto a
    Matplotlib figure.  Optionally overlays a random sample of ray paths when
    a :class:`~SimulationResult` is provided.

    The renderer registry maps compound-component types to
    :class:`~ComponentRenderer2D` instances.  Default renderers are
    registered for :class:`~Lens`, :class:`~Mirror`, and detectors.

    Attributes:
        scene: The NSQScene to visualize.
        _renderer_registry: Mapping from component class to renderer.
    """

    _RENDERER_DIM = "2D"

    def register_renderer(self, component_type: type, renderer) -> None:
        """Register a custom 2D renderer for a compound-component type.

        Args:
            component_type: The class to bind the renderer to.
            renderer: ComponentRenderer2D instance.
        """
        self._renderer_registry[component_type] = renderer

    def view(
        self,
        result: SimulationResult | None = None,
        *,
        theme=None,
        projection: str = "YZ",
        num_rays: int = 100,
        figsize: tuple[int, int] | None = None,
        title: str | None = None,
        xlim: tuple | None = None,
        ylim: tuple | None = None,
        ax: Axes | None = None,
        color_by: str = "source",
    ) -> tuple[Figure, Axes]:
        """Render the scene cross-section to a Matplotlib figure.

        When *result* is provided and contains ``ray_paths``, those paths are
        used for the ray overlay without running a new trace.  If *result* is
        ``None`` (or its ``ray_paths`` is ``None``) and ``num_rays > 0``, a
        fresh trace is run internally.

        Args:
            result: Optional SimulationResult.  If its ``ray_paths`` dict is
                populated it is used for the ray overlay directly.
            theme: Optional theme object for colours and styles. If None,
                the active theme is used.
            projection: Projection plane -- ``'YZ'`` (default), ``'XZ'``,
                or ``'XY'``.
            num_rays: Number of ray segments to sample and overlay.
                Defaults to 100.  Pass 0 to skip ray drawing entirely.
            figsize: Figure size override (width, height). None -> theme default.
            title: Optional axes title. Defaults to
                ``"NSQ Scene -- 2D Cross-Section"``.
            xlim: Optional (xmin, xmax) axis limits.
            ylim: Optional (ymin, ymax) axis limits.
            ax: Optional existing axes to plot into.
            color_by: Ray colouring strategy -- ``'source'`` (default),
                ``'bounce'``, or ``'segment'``.

        Returns:
            (fig, ax) tuple.
        """
        theme = self._resolve_theme(theme)
        fig, ax = self._make_figure(theme, figsize, ax)

        # Render each compound component
        for compound in self.scene.component_registry.compounds:
            renderer = self._renderer_registry.get(type(compound))
            if renderer is not None:
                renderer.render(compound, ax, theme=theme, projection=projection)

        # Render detectors
        from optiland.nonsequential.visualization.renderers.detector import (  # noqa: PLC0415
            DetectorRenderer2D,
        )

        det_renderer = DetectorRenderer2D()
        for det in self.scene.detectors:
            det_renderer.render(det, ax, theme=theme, projection=projection)

        if num_rays > 0:
            from optiland.nonsequential.visualization.rays import (
                NSQRays2D,  # noqa: PLC0415
            )

            existing_paths = result.ray_paths if result is not None else None
            rays = NSQRays2D(self.scene)
            rays.plot(
                ax,
                num_rays=num_rays,
                theme=theme,
                projection=projection,
                color_by=color_by,
                ray_paths=existing_paths,
            )

        ax.set_aspect("equal")
        _title = title if title is not None else "NSQ Scene -- 2D Cross-Section"
        self._apply_axes_style(
            ax, projection, theme, title=_title, xlim=xlim, ylim=ylim
        )

        import matplotlib.pyplot as plt  # noqa: PLC0415

        plt.tight_layout()
        return fig, ax
