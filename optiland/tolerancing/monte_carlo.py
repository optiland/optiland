"""Monte Carlo Module

This module contains the Monte Carlo class for performing Monte Carlo analysis
on a tolerancing system. The Monte Carlo class is a subclass of the
SensitivityAnalysis class and provides methods for running Monte Carlo
simulations, visualizing the results, and analyzing the correlation between
operands.

Kramer Harrison, 2024
"""

from __future__ import annotations

import math
import operator
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import optiland.backend as be
from optiland.tolerancing.tolerance import Tolerance

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from optiland.tolerancing.core import Tolerancing


class MonteCarlo:
    """Standalone Monte Carlo analysis for a tolerancing system.

    Unlike SensitivityAnalysis (which sweeps each perturbation in sequence),
    MonteCarlo applies all perturbations simultaneously from random samples
    on each iteration.

    Args:
        tolerancing: The tolerancing system to analyse.

    Attributes:
        tolerancing: The tolerancing system.
        operand_names: List of operand names in the tolerancing system.
        _results: DataFrame storing the Monte Carlo results.

    """

    _COMPARISONS = {
        "<=": operator.le,
        "<": operator.lt,
        ">=": operator.ge,
        ">": operator.gt,
    }

    def __init__(self, tolerancing: Tolerancing) -> None:
        self.tolerancing = tolerancing
        self.operand_names = [
            f"{i}: {operand}" for i, operand in enumerate(tolerancing.operands)
        ]
        self._results = pd.DataFrame()
        self._validate()

    def run(
        self,
        num_iterations: int,
        seed: int | None = None,
        workers: int = 1,
        *,
        callback: Callable[[int, int, dict | None], None] | None = None,
    ):
        """Executes the Monte Carlo simulation for a specified number of
        iterations.

        Args:
            num_iterations (int): The number of iterations to run the
                simulation.
            seed (int, optional): Seed for the tolerances. Each trial draws
                from its own generator, spawned from
                ``numpy.random.SeedSequence(seed)``, so a run is reproducible.
                Perturbations added with ``add_perturbation`` keep their own
                samplers and are not seeded. Defaults to None, where each
                tolerance draws from its own generator.
            workers (int, optional): Number of processes that run the trials.
                Defaults to 1 (in this process). With more than one, each
                process works on a copy of the optic, so the optic in this
                process is not changed, and the results equal those of a
                serial run with the same seed. Without a seed, a random one is
                drawn. Needs the NumPy backend and tolerances only (no
                ``add_perturbation`` perturbations, whose samplers would repeat
                the same values in every process). On Windows and macOS, call
                it from code under ``if __name__ == "__main__":``.
            callback (callable, optional): Called as
                ``callback(index, total, row)`` once per finished trial, to
                report progress. ``index`` is the trial index, ``total`` is
                ``num_iterations`` and ``row`` is a copy of the trial's result
                row. With one worker, trials are reported in order. With more,
                they are reported in this process as each chunk of trials
                finishes, so the order of the indices can vary. An exception
                raised by the callback stops the run and propagates; trials
                that have not started are cancelled. The callback must not
                modify the tolerancing system. Defaults to None.

        Returns:
            None: The results are stored in the instance variable `_results`
                as a pandas DataFrame.

        The method performs the following steps for each iteration:
            1. Resets the tolerancing system.
            2. Applies perturbations to the system.
            3. Applies compensators to the system and stores the results.
            4. Evaluates the operands and stores their values.
            5. Saves the perturbation types and values, operand values, and
                compensator values in a dictionary.
            6. Appends the dictionary to the results list.
        The final results are converted to a pandas DataFrame and stored in
            the `_results` attribute.

        Registered perturbations and compensators are reset to their nominal
        values on exit, including when a trial raises an exception or is
        interrupted. Results retain the trial values. If a run fails before
        publishing its DataFrame, results from the last completed run remain
        available and the exception propagates. Samplers are not rewound.

        Raises:
            ValueError: If ``workers`` is less than 1, or if ``workers`` is
                more than 1 with the PyTorch backend or with perturbations
                added by ``add_perturbation``.

        """
        if workers < 1:
            raise ValueError(f"workers must be at least 1, got {workers}.")
        if workers > 1:
            self._check_parallel()
            self._results = pd.DataFrame(
                self._run_parallel(num_iterations, seed, workers, callback)
            )
            return

        if seed is None:
            generators = [None] * num_iterations
        else:
            children = np.random.SeedSequence(seed).spawn(num_iterations)
            generators = [np.random.default_rng(child) for child in children]

        try:
            results = _run_trials(
                self.tolerancing, self.operand_names, generators, callback
            )
            self._results = pd.DataFrame(results)
        finally:
            self.tolerancing.reset()

    def _check_parallel(self) -> None:
        """Raise if the trials cannot run in several processes."""
        if be.get_backend() != "numpy":
            raise ValueError("workers > 1 requires the NumPy backend.")
        if not all(isinstance(p, Tolerance) for p in self.tolerancing.perturbations):
            raise ValueError(
                "workers > 1 supports tolerances (add_tolerance) only; "
                "perturbations added with add_perturbation cannot be split "
                "across processes."
            )

    def _run_parallel(
        self,
        num_iterations: int,
        seed: int | None,
        workers: int,
        callback: Callable[[int, int, dict | None], None] | None,
    ) -> list[dict]:
        """Run the trials in ``workers`` processes, in contiguous chunks.

        The chunks are small (about eight per worker), so that progress is
        reported often and a cancelled run stops soon.

        Returns:
            One result row per trial, in trial order.
        """
        seeds = np.random.SeedSequence(seed).spawn(num_iterations)
        size = max(1, math.ceil(num_iterations / (workers * 8)))
        starts = range(0, num_iterations, size)
        payload = pickle.dumps(self.tolerancing)
        results: list[dict] = [{}] * num_iterations
        executor = ProcessPoolExecutor(max_workers=min(workers, len(starts)))
        try:
            futures = {
                executor.submit(_run_chunk, payload, seeds[s : s + size]): s
                for s in starts
            }
            for future in as_completed(futures):
                for index, row in enumerate(future.result(), futures[future]):
                    results[index] = row
                    if callback is not None:
                        callback(index, num_iterations, dict(row))
        except BaseException:
            # do not wait for the chunks that are already running
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        executor.shutdown()
        return results

    def get_results(self) -> pd.DataFrame:
        """Return the Monte Carlo analysis results.

        Returns:
            pd.DataFrame: The results of the Monte Carlo simulation.

        """
        return self._results

    def yield_fraction(self, spec: dict[int | str, tuple[str, float]]) -> float:
        """Return the fraction of trials that meet every condition in a spec.

        Args:
            spec: Maps a column to a condition ``(op, value)``, where ``op``
                is one of ``"<="``, ``"<"``, ``">="`` or ``">"``. A column is
                an operand index (``0`` for the first operand) or a column
                name of ``get_results()``, such as a compensator column.

        Returns:
            The fraction of trials, between 0 and 1, that meet all conditions.
            A trial with a NaN value in a tested column fails.

        Raises:
            RuntimeError: If ``run`` has not been called.
            ValueError: If ``spec`` is empty or an operator is unknown.
            KeyError: If a column does not exist.
            IndexError: If an operand index is out of range.
        """
        self._require_results()
        if not spec:
            raise ValueError("spec must contain at least one condition.")

        passed = np.ones(len(self._results), dtype=bool)
        for key, (op, value) in spec.items():
            if op not in self._COMPARISONS:
                raise ValueError(
                    f"Unknown operator {op!r}; use one of "
                    f"{', '.join(self._COMPARISONS)}."
                )
            column = self._column(key).to_numpy(dtype=float)
            # comparisons with NaN are False, so NaN trials fail
            passed &= self._COMPARISONS[op](column, value)
        return float(passed.mean())

    def percentiles(self, q: Sequence[float] = (50, 90, 98)) -> pd.DataFrame:
        """Return percentiles of the operand and compensator values.

        Args:
            q: Percentiles to compute, between 0 and 100. Defaults to
                ``(50, 90, 98)``.

        Returns:
            One row per percentile and one column per operand and compensator.
            NaN trials are left out; use ``yield_fraction`` to count them.

        Raises:
            RuntimeError: If ``run`` has not been called.
            ValueError: If a percentile is outside [0, 100].
        """
        self._require_results()
        q = np.asarray(q, dtype=float)
        if np.any((q < 0) | (q > 100)):
            raise ValueError("Percentiles must be between 0 and 100.")

        labels = {p.label for p in self.tolerancing.perturbations}
        columns = [c for c in self._results.columns if c not in labels]
        result = self._results[columns].astype(float).quantile(q / 100)
        result.index = q
        result.index.name = "percentile"
        return result

    def _require_results(self) -> None:
        """Raise if there are no results to summarize."""
        if self._results.empty:
            raise RuntimeError("No results. Call run() first.")

    def _column(self, key: int | str) -> pd.Series:
        """Return a result column by operand index or column name."""
        if isinstance(key, int | np.integer):
            return self._results[self.operand_names[key]]
        return self._results[key]

    def view_histogram(self, kde: bool = True) -> tuple[Figure, NDArray[np.object_]]:
        """Displays a histogram of the data.

        Args:
            kde (bool): If True, a Kernel Density Estimate (KDE) is plotted.
                Otherwise, a histogram is plotted.

        """
        return self._plot(plot_type="histogram", kde=kde)

    def view_cdf(self) -> tuple[Figure, NDArray[np.object_]]:
        """Generates and displays a cumulative distribution function (CDF) plot
        of the data.
        """
        return self._plot(plot_type="cdf")

    def view_heatmap(
        self,
        figsize: tuple[float, float] = (8, 6),
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> tuple[Figure, Axes]:
        """Generates and displays a heatmap of the correlation matrix of the
        results.

        Args:
            figsize (tuple, optional): A tuple representing the size of the
                figure (width, height). Default is (8, 6).
            vmin (float, optional): Minimum value for the color scale.
                Default is None, which uses the minimum value in the data.
            vmax (float, optional): Maximum value for the color scale.
                Default is None, which uses the maximum value in the data.

        Returns:
            tuple: A tuple containing the figure and axes of the heatmap.

        """
        df = self._results
        corr = df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        fig, ax = plt.subplots(figsize=figsize)
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        sns.heatmap(
            corr,
            mask=mask,
            cmap=cmap,
            center=0,
            square=True,
            linewidths=0.5,
            vmin=vmin,
            vmax=vmax,
            cbar_kws={"shrink": 0.5},
            ax=ax,
        )
        fig.tight_layout()
        return fig, ax

    def _plot(
        self, plot_type: str, kde: bool = True
    ) -> tuple[Figure, NDArray[np.object_]]:
        """Plot the Monte Carlo analysis results.

        Args:
            plot_type (str): The type of plot to generate. Can be 'histogram'
                or 'cdf'.
            kde (bool, optional): If True, plot a Kernel Density Estimate
                (KDE) for histograms. Default is True.
        Returns:
            tuple: A tuple containing the figure and axes of the plot.
        Raises:
            ValueError: If an invalid plot type is provided.

        """
        num = len(self.operand_names)
        cols = 3
        rows = (num + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
        axes = axes.flatten()

        colors = sns.color_palette("viridis", len(self.operand_names))

        df = self._results
        for i in range(num):
            key = self.operand_names[i]
            if plot_type == "histogram":
                if kde:
                    sns.kdeplot(
                        df[key],
                        ax=axes[i],
                        color=colors[i],
                        fill=True,
                        alpha=0.3,
                    )
                else:
                    sns.histplot(
                        df[key],
                        kde=False,
                        ax=axes[i],
                        color=colors[i],
                        alpha=0.5,
                    )

            elif plot_type == "cdf":
                data = df[key]
                data_sorted = np.sort(data)
                cdf = np.arange(1, len(data_sorted) + 1) / len(data_sorted)
                axes[i].plot(data_sorted, cdf, color=colors[i])
                axes[i].fill_between(data_sorted, 0, cdf, color=colors[i], alpha=0.3)
                axes[i].grid()
                axes[i].set_xlim([None, data_sorted[-1]])
                axes[i].set_ylim([0, None])
                axes[i].set_xlabel(key)
                axes[i].set_title(key)

            else:
                raise ValueError(f"Invalid plot type: {plot_type}")

        for j in range(num, len(axes)):
            fig.delaxes(axes[j])

        fig.tight_layout()
        return fig, axes

    def _validate(self):
        """Validates the tolerancing system before performing Monte Carlo
        analysis.

        Raises:
            ValueError: If no operands are found in the tolerancing system.
            ValueError: If no perturbations are found in the tolerancing
                system.

        """
        if not self.tolerancing.operands:
            raise ValueError("No operands found in the tolerancing system.")

        if not self.tolerancing.perturbations:
            raise ValueError("No perturbations found in the tolerancing system.")


def _run_chunk(payload: bytes, seeds: list[np.random.SeedSequence]) -> list[dict]:
    """Run trials on an unpickled copy of a tolerancing system.

    Args:
        payload: The pickled ``Tolerancing``.
        seeds: One seed sequence per trial.

    Returns:
        One result row per trial.
    """
    tolerancing = pickle.loads(payload)
    names = [f"{i}: {operand}" for i, operand in enumerate(tolerancing.operands)]
    generators = [np.random.default_rng(seed) for seed in seeds]
    try:
        return _run_trials(tolerancing, names, generators)
    finally:
        tolerancing.reset()


def _run_trials(
    tolerancing: Tolerancing,
    operand_names: list[str],
    generators: list[np.random.Generator | None],
    callback: Callable[[int, int, dict | None], None] | None = None,
) -> list[dict]:
    """Run one trial per generator and return one result row per trial.

    Args:
        tolerancing: The tolerancing system.
        operand_names: Result column names of the operands.
        generators: Generator for the tolerances of each trial, or None to
            use each tolerance's own generator.
        callback: Called as ``callback(index, total, row)`` after each trial.

    Returns:
        The result rows.
    """
    results = []
    for rng in generators:
        # reset the tolerancing system
        tolerancing.reset()

        # apply perturbations, phase by phase
        for perturbation in tolerancing.ordered_perturbations():
            if rng is not None and isinstance(perturbation, Tolerance):
                perturbation.apply(rng)
            else:
                perturbation.apply()

        # apply compensators
        compensator_result = tolerancing.apply_compensators()

        # evaluate operands
        operand_values = tolerancing.evaluate()

        # save results - perturbation type & value
        result = {p.label: float(p.value) for p in tolerancing.perturbations}

        # save results - operand values
        result.update(dict(zip(operand_names, operand_values, strict=False)))

        # save results - compensator values
        result.update(compensator_result)

        results.append(result)
        if callback is not None:
            callback(len(results) - 1, len(generators), dict(result))
    return results
