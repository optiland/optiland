"""Monte Carlo analysis for thin film stacks.

Applies all perturbations simultaneously per iteration and collects
statistics, following the pattern of ``optiland.tolerancing.monte_carlo``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from optiland.tolerancing._plotting import plot_correlation_heatmap, plot_distributions

from .sensitivity_analysis import ThinFilmSensitivityAnalysis

if TYPE_CHECKING:
    import numpy as np
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from .core import ThinFilmTolerancing


class ThinFilmMonteCarlo(ThinFilmSensitivityAnalysis):
    """Monte Carlo simulation for a thin-film tolerancing setup.

    Args:
        tolerancing: A configured ``ThinFilmTolerancing`` instance.
    """

    def __init__(self, tolerancing: ThinFilmTolerancing):
        super().__init__(tolerancing)

    def run(self, num_iterations: int) -> None:  # type: ignore[override]
        """Run the Monte Carlo simulation.

        All perturbations are applied simultaneously in each iteration.

        Args:
            num_iterations: Number of Monte Carlo trials.
        """
        results: list[dict] = []

        for _ in range(num_iterations):
            self.tolerancing.reset()

            for perturbation in self.tolerancing.perturbations:
                perturbation.apply()

            operand_values = self.tolerancing.evaluate()

            result: dict = {}
            for perturbation in self.tolerancing.perturbations:
                key = str(perturbation)
                result[key] = float(perturbation.value)

            result.update(
                {
                    name: value
                    for name, value in zip(
                        self.operand_names, operand_values, strict=False
                    )
                }
            )
            results.append(result)

        self._results = pd.DataFrame(results)
        self.tolerancing.reset()

    def view_histogram(self, kde: bool = True) -> tuple[Figure, NDArray[np.object_]]:
        """Display histograms of operand distributions."""
        return self._plot(plot_type="histogram", kde=kde)

    def view_cdf(self) -> tuple[Figure, NDArray[np.object_]]:
        """Display CDF plots of operand distributions."""
        return self._plot(plot_type="cdf")

    def view_heatmap(
        self,
        figsize: tuple[float, float] = (8, 6),
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> tuple[Figure, Axes]:
        """Display a correlation heatmap of the results."""
        return plot_correlation_heatmap(self._results, figsize, vmin, vmax)

    def _plot(
        self, plot_type: str, kde: bool = True
    ) -> tuple[Figure, NDArray[np.object_]]:
        return plot_distributions(
            self._results, self.operand_names, plot_type, kde, clip_cdf_axes=False
        )

    def _validate(self) -> None:
        if not self.tolerancing.operands:
            raise ValueError("No operands found in the tolerancing system.")
        if not self.tolerancing.perturbations:
            raise ValueError("No perturbations found in the tolerancing system.")
