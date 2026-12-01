"""Sample and display optical metrics over a two-dimensional field."""

from __future__ import annotations

import logging
from math import isfinite
from typing import TYPE_CHECKING, Literal, TypedDict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

import optiland.backend as be
from optiland.analysis._plotting import finalize_figure
from optiland.analysis.base import BaseAnalysis

from .metrics import MetricValue

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from optiland._types import BEArray
    from optiland.optic import Optic

    from .metrics import FieldMapMetric

_logger = logging.getLogger(__name__)


class _FieldMapData(TypedDict):
    Hx: BEArray
    Hy: BEArray
    magnitude: BEArray
    angle: BEArray


class FieldMap(BaseAnalysis):
    """Map one optical metric over an optic's normalized two-dimensional field.

    Args:
        optic: Optical system to analyze.
        metric: Strategy that evaluates one field point at one wavelength.
        wavelengths: 'primary', 'all', or a list of wavelengths in µm.
        num_points: Number of grid points along each axis, at least two.
        shape: Keep only points in the unit disk, or use the full square grid.

    Attributes:
        data: Mapping from wavelength in µm to four aligned flat backend arrays:
            ``Hx``, ``Hy``, ``magnitude`` and ``angle``. Unavailable magnitudes and
            undefined angles are NaN. Angles are in radians.
    """

    def __init__(
        self,
        optic: Optic,
        metric: FieldMapMetric,
        wavelengths: str | list[float] = "primary",
        num_points: int = 11,
        shape: Literal["circle", "square"] = "circle",
    ) -> None:
        if num_points < 2:
            raise ValueError("num_points must be at least 2.")
        if shape not in ("circle", "square"):
            raise ValueError("shape must be 'circle' or 'square'.")
        self.metric = metric
        self.num_points = num_points
        self.shape = shape
        super().__init__(optic, wavelengths)
        if not self.data:
            raise ValueError("At least one wavelength is required.")

    def _generate_data(self) -> dict[float, _FieldMapData]:
        edge = self.num_points - 1
        offsets = be.arange(-edge, edge + 1, step=2)
        hx, hy = (grid.ravel() for grid in be.meshgrid(offsets, offsets))
        if self.shape == "circle":
            # Apply the circle mask before dividing, including exact edge points.
            inside = hx**2 + hy**2 <= edge**2
            hx, hy = hx[inside], hy[inside]
        hx, hy = hx / edge, hy / edge
        fields = [(x.item(), y.item()) for x, y in zip(hx, hy, strict=True)]
        data: dict[float, _FieldMapData] = {}
        for wp in self.wavelengths:
            wl = wp.value
            if wl in data:
                continue
            values = [self._evaluate(x, y, wl) for x, y in fields]
            data[wl] = {
                "Hx": hx,
                "Hy": hy,
                "magnitude": be.array([value.magnitude for value in values]),
                "angle": be.array(
                    [
                        value.angle if value.angle is not None else float("nan")
                        for value in values
                    ]
                ),
            }
        return data

    def _evaluate(self, hx: float, hy: float, wl: float) -> MetricValue:
        try:
            value = self.metric.evaluate(self.optic, hx, hy, wl)
        except (ValueError, ArithmeticError, RuntimeError, be.linalg.LinAlgError):
            _logger.debug(
                "Field map evaluation failed at (%s, %s), %s µm",
                hx,
                hy,
                wl,
                exc_info=True,
            )
            return MetricValue(float("nan"))
        if not isfinite(value.magnitude):
            return MetricValue(float("nan"))
        return value

    def view(
        self,
        fig_to_plot_on: Figure | None = None,
        figsize: tuple[float, float] = (7, 6),
        *,
        show: bool = True,
    ) -> tuple[Figure, Axes | tuple[Axes, ...]]:
        """Draw the map as color samples or centered, headless line segments.

        Args:
            fig_to_plot_on: Existing figure to clear and populate.
            figsize: Figure size in inches when creating a new figure.
            show: Show a standalone figure interactively if True.

        Returns:
            Figure and the map axes, as a single axes or a tuple for multiple
            wavelengths.
        """
        embedded = fig_to_plot_on is not None
        fig = fig_to_plot_on if embedded else plt.figure(figsize=figsize)
        if embedded:
            fig.clear()

        count = len(self.data)
        ncols = min(3, count)
        axes = tuple(
            fig.subplots((count + ncols - 1) // ncols, ncols, squeeze=False).flat
        )
        magnitudes = [be.to_numpy(data["magnitude"]) for data in self.data.values()]
        valid = np.concatenate(magnitudes)
        valid = valid[np.isfinite(valid)]
        vmin, vmax = (
            (float(valid.min()), float(valid.max())) if valid.size else (0.0, 1.0)
        )

        step = 2.0 / (self.num_points - 1)
        for ax, (wl, data), magnitude in zip(
            axes[:count], self.data.items(), magnitudes, strict=True
        ):
            hx, hy = be.to_numpy(data["Hx"]), be.to_numpy(data["Hy"])
            if self.metric.is_vector:
                self._draw_vectors(
                    ax, hx, hy, magnitude, be.to_numpy(data["angle"]), vmax, step
                )
            else:
                finite = np.isfinite(magnitude)
                points = ax.scatter(
                    hx[finite],
                    hy[finite],
                    c=magnitude[finite],
                    marker="s",
                    vmin=vmin,
                    vmax=vmax,
                )
                fig.colorbar(points, ax=ax, label=self.metric.unit)

            ax.set(
                xlabel="Normalized field Hx",
                ylabel="Normalized field Hy",
                title=f"{self.metric.name} ({wl:g} µm)",
                aspect="equal",
                xlim=(-1 - 0.45 * step, 1 + 0.45 * step),
                ylim=(-1 - 0.45 * step, 1 + 0.45 * step),
            )

        for ax in axes[count:]:
            ax.remove()
        fig.tight_layout()
        finalize_figure(fig, embedded, show)
        return fig, axes[0] if count == 1 else axes[:count]

    def _draw_vectors(
        self,
        ax: Axes,
        hx: np.ndarray,
        hy: np.ndarray,
        magnitude: np.ndarray,
        angle: np.ndarray,
        maximum: float,
        step: float,
    ) -> None:
        valid = np.isfinite(magnitude) & np.isfinite(angle) & (magnitude > 0)
        if not np.any(valid):
            return
        centers = np.column_stack((hx[valid], hy[valid]))
        direction = np.column_stack((np.cos(angle[valid]), np.sin(angle[valid])))
        # The largest segment spans 75% of one grid spacing across all panels.
        length = 0.75 * step * magnitude[valid] / maximum
        offset = 0.5 * length[:, None] * direction
        segments = np.stack((centers - offset, centers + offset), axis=1)
        ax.add_collection(LineCollection(segments, colors=["C0"], linewidths=1.5))
        ax.add_artist(
            AnchoredSizeBar(
                ax.transData,
                0.75 * step,
                f"{maximum:.3g} {self.metric.unit}",
                "upper right",
                color="C0",
                frameon=False,
            )
        )
