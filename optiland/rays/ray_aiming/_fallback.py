"""Solve the rays that their pupil map cannot bring to the target.

Near the edge of the reachable part of the stop, or behind a fold of the pupil, a
map or a Newton solve from far away fails. Such a ray is moved along the stop
instead, in a straight line from a solved ray. A step counts only if the ray lands
close to where the step should bring it, so the ray stays on the regular side of the
pupil.

A fold on that line does not prove that the target cannot be reached, because the
way around the fold may be open. So the rays that a fold stopped start again from
other solved rays nearby, as long as this finds more of them.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from optiland.rays.ray_aiming._stop_solver import newton_step

if TYPE_CHECKING:
    from optiland.rays.ray_aiming._ray_bundle import RayBundle

_MAX_SWEEPS = 8
# Starting points that a ray of a small group tries at once. The solved rays are far
# apart there, so that one starting point proves little.
_STARTS_SMALL_GROUP = 4
_MAX_STEPS = 20
# Fractions of the remaining way that one trace tries at once. Next to a fold, a
# step can be about as long as the distance to the fold. So a ray that needs less
# than the shortest fraction is headed for a target well behind the edge.
_FRACTIONS = np.array([1.0, 0.5, 0.25])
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


def solve_lost(rays: RayBundle, helpers: RayBundle | None = None) -> np.ndarray:
    """Move the open rays of a bundle along the stop to their targets.

    Each ray starts from its chief ray and, in the same traces, from the nearest
    solved ray. Where both arrive, the one from the chief ray counts: a target can be
    reached in more than one way, and this one depends on no other ray.

    Args:
        rays: The bundle. Its open rays are solved in place.
        helpers: More solved rays to start from, for groups with few of their own.

    Returns:
        np.ndarray: Rays that were stopped by the edge of the reachable part of the
        stop, whichever way they came. The other open rays ran out of steps or have
        no chief ray.
    """
    blocked = np.zeros(len(rays.group), dtype=bool)
    has_chief = np.isfinite(rays.maps["chief"][:, 0])
    rows = np.flatnonzero(~rays.solved & has_chief[rays.group])
    if not len(rows):
        return blocked
    bundles = [rays] if helpers is None else [rays, helpers]
    count = np.ones(len(rays.maps), dtype=int)
    if helpers is not None:
        count[helpers.group] = _STARTS_SMALL_GROUP
    # Numbers of the starting points of each ray. The chief rays are numbered first.
    tried = np.full((len(rays.group), 1 + _MAX_SWEEPS * count.max()), -1)
    tried[:, 0] = rays.group
    for sweep in range(_MAX_SWEEPS):
        column = 1 + sweep * count.max()
        starts = _SolvedRays(bundles)
        near = starts.nearest(
            rays.target[:, rows], rays.group[rows], column + count.max()
        )
        new = (near >= 0) & (near[..., None] != tried[rows][:, None]).all(axis=2)
        rank = np.cumsum(new, axis=1) - 1
        new &= rank < count[rays.group[rows]][:, None]
        index, place = np.nonzero(new)
        number = near[index, place]
        tried[rows[index], column + rank[index, place]] = number
        if sweep == 0:
            index = np.append(np.arange(len(rows)), index)
            number = np.append(rays.group[rows], number)
        if not len(index):
            break
        _start_from(rays, rows, index, starts.launch[:, number], blocked)
        # Without a new solved ray there is no better place to start from.
        if not rays.solved[rows].any():
            break
        rows = np.flatnonzero(blocked)
        if not len(rows):
            break
    return blocked


def _start_from(
    rays: RayBundle,
    rows: np.ndarray,
    index: np.ndarray,
    launch: np.ndarray,
    blocked: np.ndarray,
) -> None:
    """Move rays from one or more starting points each, all in the same traces.

    Args:
        rays: The bundle.
        rows: The rays to move.
        index: Position in ``rows`` of the ray of each starting point. The first
            starting point of a ray that arrives counts.
        launch: The starting points.
        blocked: Set or cleared for the rays that moved.
    """
    end = _march(rays, rows[index], launch)
    arrived = end.miss < rays.limits.accept
    order = np.lexsort((~arrived, index))
    moved, first = np.unique(index[order], return_index=True)
    chosen = order[first]
    rows = rows[moved]
    rays.keep(rows, end.launch[:, chosen], end.miss[chosen], end.determinant[chosen])
    open_ways = np.bincount(index, ~end.blocked)[moved] > 0
    blocked[rows] = ~open_ways & ~rays.solved[rows]


class _MarchEnd(NamedTuple):
    """Where the rays of a march ended, one entry per ray in the last axis."""

    launch: np.ndarray
    miss: np.ndarray
    determinant: np.ndarray
    blocked: np.ndarray


def _march(rays: RayBundle, rows: np.ndarray, launch: np.ndarray) -> _MarchEnd:
    """Move rays along the stop to their targets, all in the same traces.

    Args:
        rays: The bundle. It is not changed.
        rows: The rays to move. A ray can occur more than once.
        launch: Solved launch states of the same groups to start from.

    Returns:
        _MarchEnd: The last good position of each ray. ``blocked`` marks the rays
        that could not take another step.
    """
    solver, num_trials = rays.solver, len(_FRACTIONS)
    target, wavelength = rays.target[:, rows], rays.wavelength[rows]
    point, jacobian, determinant = solver.measure(launch, wavelength, target)
    error = point - target
    blocked = ~rays.regular(rows, determinant)
    on = np.flatnonzero(~blocked)
    for _ in range(_MAX_STEPS):
        on = on[np.hypot(*error[:, on]) > rays.limits.refine]
        if not len(on):
            break
        num_on = len(on)
        full_step = newton_step(jacobian[:, on], determinant[on], error[:, on])
        steps = full_step[:, None] * _FRACTIONS[:, None]
        trial = solver.moved(launch[:, on], steps)
        point, slope, area = solver.measure(
            trial, np.tile(wavelength[on], num_trials), target
        )
        new_error = point.reshape(2, num_trials, num_on) - target[:, None, on]
        planned = error[:, None, on] * (1.0 - _FRACTIONS[:, None])
        allowed = _MAX_STEP_ERROR * _FRACTIONS[:, None] * np.hypot(*error[:, on])
        good = np.hypot(*(new_error - planned)) <= allowed

        moved = good.any(axis=0)
        longest, column = good.argmax(axis=0)[moved], np.flatnonzero(moved)
        blocked[on[~moved]] = True
        on = on[moved]
        if not len(on):
            break
        chosen = longest * num_on + column
        launch[:, on], error[:, on] = trial[:, chosen], new_error[:, longest, column]
        jacobian[:, on], determinant[on] = slope[:, chosen], area[chosen]
        regular = rays.regular(rows[on], determinant[on])
        blocked[on[~regular]] = True
        on = on[regular]
    return _MarchEnd(launch, np.hypot(*error), determinant, blocked)
