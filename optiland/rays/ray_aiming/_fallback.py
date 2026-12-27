"""Solve the rays that their pupil map cannot bring to the target.

Near the edge of the reachable part of the stop, or behind a fold of the pupil, a
map or a Newton solve from far away fails. Such a ray is moved along the stop
instead, in a straight line from the chief ray. A step counts only if the ray lands
close to where the step should bring it, so the ray stays on the regular side of the
pupil.

A fold on that line does not prove that the target cannot be reached, because the
way around the fold may be open. So the rays that a fold stopped start again from
solved rays nearby, as long as this finds more of them.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from optiland.rays.ray_aiming._stop_solver import _to_backend, _to_numpy

if TYPE_CHECKING:
    from optiland.rays.ray_aiming._ray_bundle import RayBundle

_MAX_SWEEPS = 8
# Sweeps for the rays of a small group even if one finds nothing: the solved rays
# are far apart there, so that one starting point proves little.
_MIN_SWEEPS_SMALL_GROUP = 4
_MAX_STEPS = 12
# Fractions of the remaining way that one trace tries at once. Next to a fold, a
# step can be about as long as the distance to the fold. So a ray that needs less
# than the shortest fraction is headed for a target well behind the edge.
_FRACTIONS = 0.5 ** np.arange(4)
# Largest error of a step on the stop, relative to its length.
_MAX_STEP_ERROR = 0.25
# Distance between groups in the neighbour search. Targets are a few radii apart.
_GROUP_SPACING = 100.0


class _SolvedRays:
    """Solved rays that others can start from, with a search for the nearest.

    The chief rays come first, then the rays of ``bundles``. The number of a ray
    stays the same while more rays of the bundles are solved.
    """

    def __init__(self, bundles: list[RayBundle]) -> None:
        maps = bundles[0].maps
        num_groups = len(maps)
        solved = np.concatenate(
            [np.isfinite(maps["chief"][:, 0]), *(b.solved for b in bundles)]
        )
        self._number = np.append(np.flatnonzero(solved), -1)
        self.launch = np.concatenate(
            [maps["chief"].T, *(b.launch for b in bundles)], axis=1
        )
        self._radius = maps["radius"]
        target = np.concatenate(
            [np.zeros((2, num_groups)), *(b.target for b in bundles)], axis=1
        )
        group = np.concatenate([np.arange(num_groups), *(b.group for b in bundles)])
        self._tree = cKDTree(self._key(target, group)[solved])

    def _key(self, target: np.ndarray, group: np.ndarray) -> np.ndarray:
        """Search key: the stop point, with the groups far apart."""
        return np.column_stack(
            [*(target / self._radius[group]), _GROUP_SPACING * group]
        )

    def nearest(self, target: np.ndarray, group: np.ndarray, count: int) -> np.ndarray:
        """Numbers of the nearest rays of the same group, shape ``(n, count)``.

        Minus one where a group has fewer solved rays.
        """
        _, found = self._tree.query(
            self._key(target, group),
            k=np.arange(1, count + 1),
            distance_upper_bound=_GROUP_SPACING / 2.0,
        )
        return self._number[found]


def solve_from_chief(rays: RayBundle) -> np.ndarray:
    """Move the open rays of a bundle from their chief rays to their targets.

    This comes first because the result depends on no other ray: where a target can
    be reached in more than one way, it is the way straight from the stop centre.

    Args:
        rays: The bundle. Its open rays are solved in place.

    Returns:
        np.ndarray: Rays that were stopped by the edge of the reachable part of the
        stop. The other open rays ran out of steps or have no chief ray.
    """
    blocked = np.zeros(len(rays.group), dtype=bool)
    chief = rays.maps["chief"].T
    rows = np.flatnonzero(~rays.solved & np.isfinite(chief[0, rays.group]))
    if len(rows):
        blocked[rows] = _march(rays, rows, chief[:, rays.group[rows]])
    return blocked


def solve_from_neighbours(
    rays: RayBundle, blocked: np.ndarray, others: RayBundle | None = None
) -> np.ndarray:
    """Solve the blocked rays of a bundle from solved rays next to them.

    Args:
        rays: The bundle. Its blocked rays are solved in place.
        blocked: Rays that were stopped on the way from the chief ray.
        others: More rays of the same groups to start from.

    Returns:
        np.ndarray: Rays that were stopped again, whichever way they came.
    """
    blocked = blocked.copy()
    bundles = [rays] if others is None else [others, rays]
    tried = np.full((len(rays.group), _MAX_SWEEPS), -2)
    for sweep in range(_MAX_SWEEPS):
        rows = np.flatnonzero(blocked)
        if not len(rows):
            break
        starts = _SolvedRays(bundles)
        near = starts.nearest(rays.target[:, rows], rays.group[rows], sweep + 1)
        new = (near >= 0) & (near[..., None] != tried[rows][:, None]).all(axis=2)
        first = near[np.arange(len(rows)), new.argmax(axis=1)]
        rows, first = rows[new.any(axis=1)], first[new.any(axis=1)]
        if not len(rows):
            break
        tried[rows, sweep] = first
        blocked[rows] = _march(rays, rows, starts.launch[:, first])
        enough = others is None or sweep + 1 >= _MIN_SWEEPS_SMALL_GROUP
        if enough and not rays.solved[rows].any():
            break
    return blocked


def _march(rays: RayBundle, rows: np.ndarray, launch: np.ndarray) -> np.ndarray:
    """Move rays along the stop to their targets, all in the same traces.

    Args:
        rays: The bundle. What the rays reach is recorded there.
        rows: The rays to move.
        launch: Solved launch states of the same groups to start from.

    Returns:
        np.ndarray: Rays that could not take another step.
    """
    solver, num_trials = rays.solver, len(_FRACTIONS)
    target, wavelength = rays.target[:, rows], rays.wavelength[rows]
    error = solver.stop_point(launch, wavelength) - target
    jacobian, determinant = solver.jacobian(launch, wavelength, target)
    blocked = ~rays.regular(rows, determinant)
    on = np.flatnonzero(~blocked)
    for _ in range(_MAX_STEPS):
        on = on[np.hypot(*error[:, on]) > rays.limits.refine]
        if not len(on):
            break
        J11, J12, J21, J22 = jacobian[:, on]
        ex, ey = error[:, on]
        full_step = np.stack([J12 * ey - J22 * ex, J21 * ex - J11 * ey])
        full_step /= determinant[on]
        steps = full_step[:, None] * _FRACTIONS[:, None]
        bound = solver.stop.param.bind(*_to_backend(np.tile(launch[:, on], num_trials)))
        trial = _to_numpy(bound.launch(*_to_backend(steps.reshape(2, -1))))
        hit = solver.stop_point(trial, np.tile(wavelength[on], num_trials))
        trial = trial.reshape(6, num_trials, -1)
        new_error = hit.reshape(2, num_trials, -1) - target[:, None, on]
        planned = error[:, None, on] * (1.0 - _FRACTIONS[:, None])
        allowed = _MAX_STEP_ERROR * _FRACTIONS[:, None] * np.hypot(ex, ey)
        good = np.hypot(*(new_error - planned)) <= allowed

        moved = good.any(axis=0)
        longest, column = good.argmax(axis=0)[moved], np.flatnonzero(moved)
        blocked[on[~moved]] = True
        on = on[moved]
        if not len(on):
            break
        launch[:, on] = trial[:, longest, column]
        error[:, on] = new_error[:, longest, column]
        jacobian[:, on], determinant[on] = solver.jacobian(
            launch[:, on], wavelength[on], target[:, on]
        )
        regular = rays.regular(rows[on], determinant[on])
        blocked[on[~regular]] = True
        on = on[regular]
    rays.keep(rows, launch, np.hypot(*error), determinant)
    return blocked
