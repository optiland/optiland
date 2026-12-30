"""The random kick shared by iterated local search and multi-start.

A kick moves every variable of a problem by a uniform random step in scaled
variable space. A variable with finite bounds moves by up to the kick strength
times the width of its bounds and is clipped to them; a variable without bounds
moves by up to the kick strength. A kick whose merit is not finite is redrawn.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import optiland.backend as be

if TYPE_CHECKING:
    from optiland.optimization.problem import OptimizationProblem


class KickBox(NamedTuple):
    """Kick size and limits of each variable, in scaled units.

    Attributes:
        scale: Largest step of each variable.
        lower: Lower bounds (``-inf`` if unset).
        upper: Upper bounds (``inf`` if unset).
    """

    scale: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def variable_bounds(problem: OptimizationProblem) -> tuple[np.ndarray, np.ndarray]:
    """Scaled lower and upper bounds of the variables (``±inf`` if unset).

    Args:
        problem: The optimization problem.

    Returns:
        The lower and the upper bounds, one entry per variable.
    """
    variables = problem.variables
    lower = np.full(len(variables), -np.inf)
    upper = np.full(len(variables), np.inf)
    for i, var in enumerate(variables):
        lo, hi = var.bounds
        if lo is not None:
            lower[i] = float(be.to_numpy(lo))
        if hi is not None:
            upper[i] = float(be.to_numpy(hi))
    return lower, upper


def kick_box(problem: OptimizationProblem, strength: float) -> KickBox:
    """Return the kick size and limits for a kick of relative size ``strength``.

    Args:
        problem: The optimization problem.
        strength: Largest step, relative to each variable's scaled bound width
            (or in scaled units for an unbounded variable).

    Returns:
        The :class:`KickBox` of the problem's variables.
    """
    lower, upper = variable_bounds(problem)
    finite = np.isfinite(lower) & np.isfinite(upper)
    scale = np.where(finite, upper - lower, 1.0) * strength
    return KickBox(scale, lower, upper)


def read_values(problem: OptimizationProblem) -> np.ndarray:
    """Return the current scaled values of continuous variables.

    Args:
        problem: The optimization problem.

    Returns:
        One value per variable.
    """
    return np.array([float(be.to_numpy(var.value)) for var in problem.variables])


def write_values(problem: OptimizationProblem, x: np.ndarray) -> None:
    """Write scaled values into the variables and update the optics.

    Args:
        problem: The optimization problem.
        x: One value per variable.
    """
    for var, value in zip(problem.variables, x, strict=True):
        var.update(float(value))
    problem.update_optics()


def problem_merit(problem: OptimizationProblem) -> float:
    """Return the current merit, ``sum(r ** 2)``.

    Args:
        problem: The optimization problem.
    """
    return float(be.to_numpy(problem.sum_squared()))


def draw_kick(
    problem: OptimizationProblem,
    rng: np.random.Generator,
    x: np.ndarray,
    box: KickBox,
    max_redraws: int,
) -> bool:
    """Write a kicked copy of ``x`` into the problem.

    Args:
        problem: The optimization problem.
        rng: Random generator of the kick.
        x: Scaled values to kick from.
        box: Kick size and limits.
        max_redraws: Redraws allowed for a kick with a non-finite merit.

    Returns:
        False if no draw had a finite merit. The problem then holds the last
        rejected draw, which the caller must overwrite or discard.
    """
    for _ in range(max_redraws + 1):
        step = rng.uniform(-box.scale, box.scale)
        write_values(problem, np.clip(x + step, box.lower, box.upper))
        if np.isfinite(problem_merit(problem)):
            return True
    return False
