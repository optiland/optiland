"""Shared plotting helpers for the tolerancing analyses.

Private module used by the optical and thin-film Monte Carlo and sensitivity
analyses so the plotting code lives in a single place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray


def plot_sensitivity_grid(
    df: pd.DataFrame,
    operand_names: Sequence[str],
    figsize: tuple[float, float],
    sharex: Literal["none", "all", "row", "col"] | bool,
    sharey: Literal["none", "all", "row", "col"] | bool,
) -> tuple[Figure, list[Axes]]:
    """Plot operand responses versus perturbation value as a grid of subplots.

    Args:
        df: Results with ``perturbation_type``, ``perturbation_value`` and one
            column per operand name.
        operand_names: Operand column names, one per subplot row.
        figsize: Size (width, height) of a single subplot.
        sharex: Sharing of the x-axis between subplots.
        sharey: Sharing of the y-axis between subplots.

    Returns:
        Tuple of the figure and the list of its axes.
    """
    unique_types = df["perturbation_type"].unique()

    m = len(operand_names)
    n = len(unique_types)

    size_x = m * figsize[0]
    size_y = n * figsize[1]

    fig, axes = plt.subplots(
        m,
        n,
        figsize=(size_y, size_x),
        sharex=sharex,
        sharey=sharey,
    )

    # handle single row and/or column
    axes = np.array(axes).reshape(m, n)

    for i, name in enumerate(operand_names):
        for j, pert_type in enumerate(unique_types):
            x = df.loc[df.perturbation_type == pert_type, "perturbation_value"].values
            y = df.loc[df.perturbation_type == pert_type, name].values

            axes[i, j].plot(be.to_numpy(x), be.to_numpy(y), color=f"C{i}", linewidth=2)
            axes[i, j].grid()

            if j == 0:
                axes[i, j].set_ylabel(name)

            if i == m - 1:
                axes[i, j].set_xlabel(pert_type)

    fig.tight_layout()

    return fig, fig.get_axes()


def plot_correlation_heatmap(
    df: pd.DataFrame,
    figsize: tuple[float, float],
    vmin: float | None,
    vmax: float | None,
) -> tuple[Figure, Axes]:
    """Plot the lower triangle of the correlation matrix of ``df``.

    Args:
        df: Results whose columns are correlated.
        figsize: Size (width, height) of the figure.
        vmin: Minimum value of the color scale, or None for the data minimum.
        vmax: Maximum value of the color scale, or None for the data maximum.

    Returns:
        Tuple of the figure and axes of the heatmap.
    """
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


def plot_distributions(
    df: pd.DataFrame,
    operand_names: Sequence[str],
    plot_type: str,
    kde: bool,
    clip_cdf_axes: bool,
) -> tuple[Figure, NDArray[np.object_]]:
    """Plot per-operand histograms or CDFs on a grid with three columns.

    Args:
        df: Monte Carlo results with one column per operand name.
        operand_names: Operand column names, one per subplot.
        plot_type: Either ``"histogram"`` or ``"cdf"``.
        kde: If True, histograms are drawn as filled KDE curves.
        clip_cdf_axes: If True, CDF axes are limited to start the y-axis at 0
            and end the x-axis at the largest sample.

    Returns:
        Tuple of the figure and the flat array of axes.

    Raises:
        ValueError: If ``plot_type`` is not valid.
    """
    num = len(operand_names)
    cols = 3
    rows = (num + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = np.atleast_1d(axes).flatten()

    colors = sns.color_palette("viridis", num)

    for i in range(num):
        key = operand_names[i]
        if plot_type == "histogram":
            if kde:
                sns.kdeplot(df[key], ax=axes[i], color=colors[i], fill=True, alpha=0.3)
            else:
                sns.histplot(df[key], kde=False, ax=axes[i], color=colors[i], alpha=0.5)

        elif plot_type == "cdf":
            data = df[key]
            data_sorted = np.sort(data)
            cdf = np.arange(1, len(data_sorted) + 1) / len(data_sorted)
            axes[i].plot(data_sorted, cdf, color=colors[i])
            axes[i].fill_between(data_sorted, 0, cdf, color=colors[i], alpha=0.3)
            axes[i].grid()
            if clip_cdf_axes:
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
