"""The rays of one aiming call, and the two ways to bring them to their targets.

A ray that starts from a fitted pupil map is almost there. The derivative of the map
corrects it, which costs one trace per step. A ray that starts from a linear map goes
to the Newton solver instead, which measures its own Jacobian.

Either way a ray counts as solved only if a trace of its launch lands on the
target and it lies on the regular side of the pupil.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from optiland.rays.ray_aiming._pupil_poly import evaluate_maps
from optiland.rays.ray_aiming._stop_solver import _to_backend, _to_numpy

if TYPE_CHECKING:
    from optiland.rays.ray_aiming._stop_solver import StopSolver
    from optiland.rays.ray_aiming.parameterization import BoundLaunch

# Corrections with the derivative of the map.
_MAX_CORRECTIONS = 2
# Newton steps for a ray that is still not exact.
_MAX_REFINEMENTS = 3
# Largest miss of the starting ray, in stop radii. A regular ray starts much
# closer. One that starts farther away may belong to another part of the pupil,
# and the determinant of the map says nothing about it.
_MAX_MAP_MISS = 0.05
_MAX_LINEAR_MISS = 0.25
# How far above the refinement limit a corrected ray may stay.
_ROUGH = 10.0
# A Newton step helps if it leaves less than this part of the miss.
_SLOW = 0.25


@dataclass(frozen=True)
class AimingLimits:
    """Largest misses at the stop, in mm.

    Attributes:
        accept: A ray with a smaller miss counts as solved.
        refine: A ray with a larger miss is corrected again, if it can be.
    """

    accept: float
    refine: float


class RayBundle:
    """Rays of one or more groups and how far their solution has come.

    All arrays are NumPy arrays with one entry per ray in the last axis.

    Attributes:
        solver: Traces rays to the stop and solves single rays.
        maps: The pupil map of each group.
        limits: When a ray is solved.
        group: Index of the group of each ray.
        wavelength: Wavelength of each ray.
        target: Local stop coordinates that each ray must hit, in mm.
        launch: Launch states ``(x, y, z, L, M, N)``. Only valid where solved.
        miss: Distance to the target in mm. NaN for a ray that does not arrive.
        solved: Which rays are solved.
        folded: Rays that have hit their target from behind a fold of the pupil.
            Such a hit does not solve a ray.
    """

    def __init__(
        self,
        solver: StopSolver,
        maps: np.ndarray,
        limits: AimingLimits,
        group: np.ndarray,
        target: np.ndarray,
    ) -> None:
        """Set up a bundle. No ray is traced yet."""
        self.solver, self.maps, self.limits = solver, maps, limits
        self.group, self.target = group, target
        self.wavelength = maps["field"][group, 2]
        n = len(group)
        self.launch = np.full((6, n), np.nan)
        self.miss = np.full(n, np.nan)
        self.solved = np.zeros(n, dtype=bool)
        self.folded = np.zeros(n, dtype=bool)

    def _chief(self, rows: np.ndarray) -> BoundLaunch:
        """The launch parameterization of some rays around their chief rays."""
        chief = self.maps["chief"][self.group[rows]].T
        return self.solver.stop.param.bind(*_to_backend(chief))

    def _launch_at(self, rows: np.ndarray, offset: np.ndarray) -> np.ndarray:
        """Launch states of some rays at the launch parameters ``offset``."""
        return _to_numpy(self._chief(rows).launch(*_to_backend(offset)))

    def _offset_of(self, rows: np.ndarray, launch: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`_launch_at`."""
        return _to_numpy(self._chief(rows).project(*_to_backend(launch)))

    def offset(self) -> np.ndarray:
        """Launch parameters ``(xi, eta)`` relative to the chief ray.

        Returns:
            np.ndarray: Shape ``(2, num_rays)``, NaN for a ray that is not solved.
        """
        offset = self._offset_of(np.arange(len(self.group)), self.launch)
        return np.where(self.solved, offset, np.nan)

    def _is_near(
        self, rows: np.ndarray, distance: np.ndarray, limit: float
    ) -> np.ndarray:
        """Which distances on the stop are below ``limit`` stop radii."""
        return np.hypot(*distance) <= limit * self.maps["radius"][self.group[rows]]

    def regular(self, rows: np.ndarray, determinant: np.ndarray) -> np.ndarray:
        """Which rays have the determinant sign of the regular side of the pupil."""
        return determinant * self.maps["fold_sign"][self.group[rows]] > 0.0

    def keep(
        self,
        rows: np.ndarray,
        launch: np.ndarray,
        miss: np.ndarray,
        determinant: np.ndarray,
    ) -> None:
        """Record traced rays, and which of them are solved.

        Args:
            rows: The rays.
            launch: Their launch states, as traced.
            miss: Their distance to the target.
            determinant: Determinant of the launch with respect to the stop point
                or of its inverse. Only the sign counts.
        """
        hit = miss < self.limits.accept
        regular = self.regular(rows, determinant)
        self.launch[:, rows], self.miss[rows] = launch, miss
        self.solved[rows] = hit & regular
        self.folded[rows] |= hit & ~regular

    def start(self) -> None:
        """Solve the rays from their pupil maps, as far as this works."""
        fitted = self.maps["order"][self.group] > 0
        if fitted.any():
            self._correct(np.flatnonzero(fitted))
        if not fitted.all():
            self._solve(np.flatnonzero(~fitted))

    def _correct(self, rows: np.ndarray) -> None:
        """Start rays from their fitted maps and correct them.

        The derivative of the map replaces the inverse Jacobian of each ray, so a
        step costs one trace. It is a step only if it brings the ray closer.
        """
        target, wavelength = self.target[:, rows], self.wavelength[rows]
        offset, slope = evaluate_maps(self.maps, self.group[rows], target)
        launch = self._launch_at(rows, offset)
        error = self.solver.stop_point(launch, wavelength) - target
        miss = np.hypot(*error)
        near = self._is_near(rows, error, _MAX_MAP_MISS)
        start = offset.copy()
        for _ in range(_MAX_CORRECTIONS):
            on = np.flatnonzero(near & (miss > self.limits.refine))
            if not len(on):
                break
            step = np.einsum("abn,bn->an", slope[..., on], error[:, on])
            new_offset = offset[:, on] - step
            new_launch = self._launch_at(rows[on], new_offset)
            new_error = self.solver.stop_point(new_launch, wavelength[on])
            new_error -= target[:, on]
            new_miss = np.hypot(*new_error)
            better = new_miss < miss[on]
            on = on[better]
            offset[:, on], launch[:, on] = new_offset[:, better], new_launch[:, better]
            error[:, on], miss[on] = new_error[:, better], new_miss[better]
        determinant = _determinant(slope)
        # Where the map is poor, two corrections leave more of the starting point
        # than a result may depend on. Newton steps with a new Jacobian finish. A
        # ray that they hardly help is close to a fold and needs the fallback.
        last_miss = np.full(len(rows), np.inf)
        for _ in range(_MAX_REFINEMENTS):
            slow = miss > _SLOW * last_miss
            rough = np.flatnonzero(near & ~slow & (miss > _ROUGH * self.limits.refine))
            if not len(rough):
                break
            last_miss[rough] = miss[rough]
            launch[:, rough], miss[rough], _, determinant[rough] = self.solver.refine(
                launch[:, rough], wavelength[rough], target[:, rough]
            )
            offset[:, rough] = self._offset_of(rows[rough], launch[:, rough])
        near &= self._is_near(rows, _stop_shift(slope, offset - start), _MAX_MAP_MISS)
        self.keep(rows, launch, np.where(near, miss, np.nan), determinant)

    def _solve(self, rows: np.ndarray) -> None:
        """Start rays from their linear maps and solve them one by one, batched."""
        target, wavelength = self.target[:, rows], self.wavelength[rows]
        offset, slope = evaluate_maps(self.maps, self.group[rows], target)
        launch = self._launch_at(rows, offset)
        error = self.solver.stop_point(launch, wavelength) - target
        miss, determinant = np.hypot(*error), _determinant(slope)
        # The solver cannot move a ray that does not reach the stop, but would
        # spend a full line search on it.
        near = self._is_near(rows, error, _MAX_LINEAR_MISS)
        on = np.flatnonzero(near & (miss > self.limits.refine))
        if len(on):
            found, converged = self.solver.solve(
                launch[:, on], wavelength[on], target[:, on]
            )
            on, found = on[converged], found[:, converged]
        if len(on):
            launch[:, on], miss[on], _, determinant[on] = self.solver.refine(
                found, wavelength[on], target[:, on]
            )
            shift = self._offset_of(rows[on], launch[:, on]) - offset[:, on]
            shift = _stop_shift(slope[..., on], shift)
            near[on] = self._is_near(rows[on], shift, _MAX_LINEAR_MISS)
        self.keep(rows, launch, np.where(near, miss, np.nan), determinant)


def _determinant(slope: np.ndarray) -> np.ndarray:
    """Determinants of matrices of shape ``(2, 2, n)``."""
    return slope[0, 0] * slope[1, 1] - slope[0, 1] * slope[1, 0]


def _stop_shift(slope: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """How far a change of the launch moves a ray on the stop, says its map.

    Args:
        slope: Derivative of the map, shape ``(2, 2, n)``.
        offset: Change of the launch parameters, shape ``(2, n)``.
    """
    x, y = offset
    shift = np.stack(
        [slope[1, 1] * x - slope[0, 1] * y, slope[0, 0] * y - slope[1, 0] * x]
    )
    return shift / _determinant(slope)
