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

from optiland.rays.ray_aiming._stop_solver import _to_backend, _to_numpy, newton_step

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.rays.ray_aiming._ray_bundle import RayBundle

_MAX_SWEEPS = 8
# Sweeps for the rays of a small group even if one finds nothing: the solved rays
# are far apart there, so that one starting point proves little.
_MIN_SWEEPS_SMALL_GROUP = 4
_MAX_STEPS = 20
# Fractions of the remaining way that one trace tries at once. Next to a fold, a
# step can be about as long as the distance to the fold. So a ray that needs less
# than the shortest fraction is headed for a target well behind the edge.
_FRACTIONS = 0.5 ** np.arange(3)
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


def solve_lost(
    rays: RayBundle,
    get_helpers: Callable[[np.ndarray], RayBundle | None] | None = None,
) -> np.ndarray:
    """Move the open rays of a bundle along the stop to their targets.

    Each ray starts from its chief ray and, in the same traces, from the nearest
    solved ray. Where both arrive, the one from the chief ray counts: a target can be
    reached in more than one way, and this one depends on no other ray.

    Args:
        rays: The bundle. Its open rays are solved in place.
        get_helpers: Supplies more solved rays of the same groups to start from,
            given the rays that are still blocked. Asked once, if there are any.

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
    tried = np.full((len(rays.group), _MAX_SWEEPS), -1)
    tried[rows, 0] = _start_both_ways(rays, rows, blocked)

    helpers = get_helpers(blocked) if get_helpers and blocked.any() else None
    bundles = [rays] if helpers is None else [rays, helpers]
    for sweep in range(1, _MAX_SWEEPS):
        enough = helpers is None or sweep >= _MIN_SWEEPS_SMALL_GROUP
        if enough and not rays.solved[rows].any():
            break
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
        end = _march(rays, rows, starts.launch[:, first])
        rays.keep(rows, end.launch, end.miss, end.determinant)
        blocked[rows] = end.blocked & ~rays.solved[rows]
    return blocked


def _start_both_ways(
    rays: RayBundle, rows: np.ndarray, blocked: np.ndarray
) -> np.ndarray:
    """Move rays from the chief ray and from the nearest solved ray at once.

    Args:
        rays: The bundle.
        rows: The rays to move.
        blocked: Set for the rays that no way was left open for.

    Returns:
        np.ndarray: Numbers of the nearest rays in :class:`_SolvedRays`.
    """
    starts, group = _SolvedRays([rays]), rays.group[rows]
    near = starts.nearest(rays.target[:, rows], group, 1)[:, 0]
    # The chief rays come first in the numbering, and may be the nearest too.
    second = np.flatnonzero(near >= len(rays.maps))
    end = _march(
        rays,
        np.append(rows, rows[second]),
        starts.launch[:, np.append(group, near[second])],
    )
    chosen = np.arange(len(rows))
    missed = ~(end.miss[second] < rays.limits.accept)
    chosen[second[missed]] = len(rows) + np.flatnonzero(missed)
    rays.keep(rows, end.launch[:, chosen], end.miss[chosen], end.determinant[chosen])
    both = end.blocked[: len(rows)] & end.blocked[chosen]
    blocked[rows] = both & ~rays.solved[rows]
    return near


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
        bound = solver.stop.param.bind(*_to_backend(np.tile(launch[:, on], num_trials)))
        trial = _to_numpy(bound.launch(*_to_backend(steps.reshape(2, -1))))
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
