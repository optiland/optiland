"""Ray aiming with fitted pupil maps.

:class:`AimingEngine` aims the rays of all fields and wavelengths of a call
together:

1. Look up the pupil map of each group (one field at one wavelength), or fit it to
   a few exact rays.
2. Start each ray from its map, trace it to the stop, and correct it.
3. Accept a ray only if its own trace hits the target from the regular side of
   the pupil.

The maps are only starting values, so results do not depend on earlier calls.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland._epoch import evaluation_epoch
from optiland.distribution import HexagonalDistribution
from optiland.paraxial_path import paraxial_seed_scope
from optiland.rays.ray_aiming._aiming_call import AimingCall, AimingStop
from optiland.rays.ray_aiming._calibration import BatchCalibration
from optiland.rays.ray_aiming._fallback import solve_lost
from optiland.rays.ray_aiming._pupil_poly import (
    PUPIL_MAP,
    PupilMapStore,
    fit_coefficients,
    linear_coefficients,
)
from optiland.rays.ray_aiming._ray_bundle import AimingLimits, RayBundle
from optiland.rays.ray_aiming._stop_solver import (
    StopSolver,
    _no_graph,
    _to_backend,
    _to_numpy,
)
from optiland.rays.ray_aiming.pupil_map import to_float
from optiland.utils import machine_eps

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.rays.ray_aiming._calibration import Calibration

# The tolerance that stands for "not given": the limit is then also relative.
_DEFAULT_TOL = 1e-6
_RELATIVE_ACCEPT = 1e-7
_RELATIVE_REFINE = 1e-11
# Both limits stay above this many rounding errors of the stop radius.
_MIN_ROUNDINGS = 300.0
# Requests with lost rays whose outcome is kept.
_MAX_OUTCOMES = 64
# A group with fewer rays is solved from its linear map. A fit does not pay off.
_MIN_RAYS_FOR_FIT = 40
# Largest miss of the rays that a map is fitted to, in stop radii. The fit leaves a
# larger error.
_FIT_ACCURACY = 1e-7
# Stop radii, relative to that of the fit, for which a stored map is still used.
_RADIUS_RANGE = (0.5, 1.05)


class RayStatus(IntEnum):
    """How the solve of a ray ended.

    ``NOT_CONVERGED``: the solver gave up before it could tell whether the target can
    be reached. ``UNREACHABLE``: the ray was stopped by the edge of the part of the
    stop that the field can reach: a fold of the pupil, a total reflection or a missed
    surface.
    """

    SOLVED = 0
    NOT_CONVERGED = 1
    UNREACHABLE = 2


@dataclass(frozen=True)
class AimedRays:
    """Result of one aiming call. All but the launch are NumPy arrays.

    Attributes:
        launch: Launch states ``(x, y, z, L, M, N)`` in the order of the request,
            as arrays of the active backend. NaN for a lost ray.
        status: :class:`RayStatus` of each ray.
        miss: Distance of each ray to its target at the stop in mm.
        start_miss: The same at the start of the solve.
        steps: Corrections and Newton steps of each ray.
        lost_at_first: Rays that their map did not lead to. The fallback took over.
        refolded: Solved rays that first hit their target from behind a fold.
        group: Index of the group of each ray.
        field: ``(Hx, Hy, wavelength)`` of the groups, shape ``(num_groups, 3)``.
        chief_strategy: How the chief ray of each group was found, in the words
            of ``RobustFieldReport.chief_seed_strategy``.
        edge_probe_fallbacks: Number of edge rays that each group's calibration in
            this call did not solve.
        map_order: Order of the pupil map of each group. Zero for a linear map
            from the edge rays only.
    """

    launch: tuple
    status: np.ndarray
    miss: np.ndarray
    start_miss: np.ndarray
    steps: np.ndarray
    lost_at_first: np.ndarray
    refolded: np.ndarray
    group: np.ndarray
    field: np.ndarray
    chief_strategy: np.ndarray
    edge_probe_fallbacks: np.ndarray
    map_order: np.ndarray


@dataclass(frozen=True)
class _FoundMaps:
    """Pupil maps of the groups of a call, and how they were found.

    Attributes:
        maps: One map per group.
        chief_strategy: See :class:`AimedRays`.
        edge_probe_fallbacks: See :class:`AimedRays`.
        reach: Fraction of each field up to which its chief ray could be followed.
    """

    maps: np.ndarray
    chief_strategy: np.ndarray
    edge_probe_fallbacks: np.ndarray
    reach: np.ndarray


@dataclass(frozen=True)
class _Outcome:
    """What the fallback found for the lost rays of a request.

    The same request often comes again, for example with each redraw. Lost rays are
    the expensive ones, so the fallback runs once for them.

    Attributes:
        rows: The rays that the fallback solved.
        launch: Their launch states.
        blocked: Which rays of the request were stopped, see :func:`solve_lost`.
    """

    rows: np.ndarray
    launch: np.ndarray
    blocked: np.ndarray

    @classmethod
    def of(cls, rays: RayBundle, lost: np.ndarray, blocked: np.ndarray) -> _Outcome:
        """The outcome for the rays that were ``lost`` before the fallback."""
        rows = np.flatnonzero(lost & rays.solved)
        return cls(rows, rays.launch[:, rows], blocked.copy())

    def repeat(self, rays: RayBundle) -> np.ndarray:
        """Solve the same rays again, from their launch states.

        Args:
            rays: A bundle for the same request. Its lost rays are solved in place.

        Returns:
            np.ndarray: As for :func:`solve_lost`.
        """
        open_rows = ~rays.solved[self.rows]
        if open_rows.any():
            rays.solve_from(self.rows[open_rows], self.launch[:, open_rows])
        return self.blocked & ~rays.solved


def _request_key(rays: RayBundle, state: int) -> tuple:
    """Identifies a request, the state of the system and the precision."""
    request = (rays.maps["field"], rays.group, rays.target)
    return state, rays.limits, *(values.tobytes() for values in request)


class AimingEngine:
    """Aims rays at the stop with fitted pupil maps, for many fields at once.

    Attributes:
        optic: The optical system.
        max_iter: Maximum number of iterations of the Newton solver.
        tol: Largest miss of a solved ray at the stop in mm. The value 1e-6 is the
            default and also limits the miss to 1e-7 of the stop radius.
    """

    def __init__(
        self, optic: Optic, max_iter: int = 20, tol: float = _DEFAULT_TOL
    ) -> None:
        """Set up the engine with an empty store of pupil maps."""
        self.optic = optic
        self.max_iter = max_iter
        self.tol = tol
        self._store = PupilMapStore()
        self._outcomes: dict[tuple, _Outcome] = {}
        points = HexagonalDistribution()
        points.generate_points(num_rings=3)
        self._fit_points = _to_numpy((points.x, points.y)).astype(float)

    def aim(self, fields: tuple, wavelengths: Any, pupil_coords: tuple) -> AimedRays:
        """Aim rays. The arguments are those of ``BaseRayAimer.aim_rays``.

        Args:
            fields: Normalized field coordinates ``(Hx, Hy)``.
            wavelengths: Wavelengths in microns.
            pupil_coords: Normalized pupil coordinates ``(Px, Py)``.

        Returns:
            AimedRays: The launches and how they were found. A ray that cannot be
            solved is NaN there and raises no error.
        """
        with paraxial_seed_scope(), evaluation_epoch((self.optic,)):
            call = AimingCall.from_request(fields, wavelengths, pupil_coords)
            stop = AimingStop.for_optic(self.optic)
            limits = self._limits(to_float(stop.radius))
            solver = StopSolver(self.optic, stop, self.max_iter, limits.accept)
            field, group = _group_rays(_to_numpy((call.Hx, call.Hy, call.wavelengths)))
            target = _to_numpy((call.Px, call.Py)).astype(float) * to_float(stop.radius)
            with _no_graph():
                found = self._find_maps(field, np.bincount(group), solver, limits)
                bundle = RayBundle(solver, found.maps, limits, group, target)
                bundle.start()
                lost_at_first = ~bundle.solved
                status = self._solve_lost(bundle, found.reach)
                launch = _to_backend(np.where(bundle.solved, bundle.launch, np.nan))
            launch = solver.with_derivative(call, launch, bundle.solved)
        return AimedRays(
            launch=launch,
            status=status,
            miss=bundle.miss,
            start_miss=bundle.start_miss,
            steps=bundle.steps,
            lost_at_first=lost_at_first,
            refolded=bundle.folded & bundle.solved,
            group=group,
            field=field,
            chief_strategy=found.chief_strategy,
            edge_probe_fallbacks=found.edge_probe_fallbacks,
            map_order=found.maps["order"],
        )

    def _limits(self, radius: float) -> AimingLimits:
        """Largest misses at a stop of this radius, in mm."""
        rounding = _MIN_ROUNDINGS * machine_eps(be.zeros(1)) * radius
        accept = self.tol
        if accept == _DEFAULT_TOL:
            accept = min(accept, _RELATIVE_ACCEPT * radius)
        return AimingLimits(
            accept=max(accept, rounding),
            refine=max(min(accept, _RELATIVE_REFINE * radius), rounding),
        )

    def _find_maps(
        self,
        field: np.ndarray,
        num_rays: np.ndarray,
        solver: StopSolver,
        limits: AimingLimits,
    ) -> _FoundMaps:
        """Pupil maps of the groups: stored ones that are fresh, else new ones.

        Args:
            field: ``(Hx, Hy, wavelength)`` of the groups.
            num_rays: Number of rays of each group.
            solver: Solver for the present state of the system.
            limits: When a calibration ray is solved.

        Returns:
            _FoundMaps: The maps. The chief ray of a map is NaN if it cannot be
            solved.
        """
        self._store.sync(self.optic)
        maps, fresh = self._store.find(field)
        scale = to_float(solver.stop.radius) / maps["radius"]
        fresh &= (scale >= _RADIUS_RANGE[0]) & (scale <= _RADIUS_RANGE[1])
        strategy = np.full(len(field), "cached_map", dtype=object)
        edge_fallbacks = np.zeros(len(field), dtype=int)
        reach = np.ones(len(field))

        stale = np.flatnonzero(~fresh)
        if len(stale):
            earlier = maps["chief_offset"][stale].T
            calibration = BatchCalibration(solver, *field[stale].T).run(
                earlier if np.isfinite(earlier).any() else None
            )
            maps[stale] = _linear_maps(field[stale], calibration, solver)
            strategy[stale] = calibration.strategy
            edge_fallbacks[stale] = (~calibration.edges_converged).sum(axis=1)
            reach[stale] = calibration.reach

        solved = np.isfinite(maps["chief"][:, 0])
        to_fit = solved & (maps["order"] == 0) & (num_rays >= _MIN_RAYS_FOR_FIT)
        if to_fit.any():
            maps[to_fit] = self._fit(maps[to_fit], solver, limits)
        new = solved & (~fresh | to_fit)
        if new.any():
            self._store.put(maps[new])
        return _FoundMaps(maps, strategy, edge_fallbacks, reach)

    def _fit(
        self, maps: np.ndarray, solver: StopSolver, limits: AimingLimits
    ) -> np.ndarray:
        """Fit linear maps again, to exact rays all over the stop.

        A point that the linear map does not lead to is left out. The fallback would
        find some more, but costs more than a better map saves.
        """
        limits = _fit_limits(solver, limits)
        rays = self._rays_at_fit_points(np.arange(len(maps)), maps, solver, limits)
        rays.start()
        offset = rays.offset().reshape(2, len(maps), -1).swapaxes(0, 1)
        maps["coefficients"], maps["order"] = fit_coefficients(
            self._fit_points, offset, maps["coefficients"]
        )
        return maps

    def _rays_at_fit_points(
        self,
        groups: np.ndarray,
        maps: np.ndarray,
        solver: StopSolver,
        limits: AimingLimits,
    ) -> RayBundle:
        """The calibration rays of some groups, not solved yet."""
        num_points = self._fit_points.shape[1]
        target = maps["radius"][groups][:, None] * self._fit_points[:, None]
        return RayBundle(
            solver,
            maps,
            limits,
            group=np.repeat(groups, num_points),
            target=target.reshape(2, -1),
        )

    def _solve_lost(self, rays: RayBundle, reach: np.ndarray) -> np.ndarray:
        """Solve the rays that their maps have not solved, from solved ones.

        Args:
            rays: The rays of the call.
            reach: Fraction of each field up to which its chief ray was followed.

        Returns:
            np.ndarray: The :class:`RayStatus` of each ray.
        """
        blocked = np.zeros(len(rays.group), dtype=bool)
        if not rays.solved.all():
            lost = ~rays.solved
            key = _request_key(rays, self._store.state)
            if key in self._outcomes:
                blocked = self._outcomes[key].repeat(rays)
            else:
                blocked = solve_lost(rays, self._helpers(rays))
                self._outcomes[key] = _Outcome.of(rays, lost, blocked)
                if len(self._outcomes) > _MAX_OUTCOMES:
                    del self._outcomes[next(iter(self._outcomes))]
        # Without a chief ray: something on the way to the field stopped it, unless
        # the field is not even a number.
        maps = rays.maps
        no_chief = np.isnan(maps["chief"][:, 0]) & np.isfinite(maps["field"]).all(
            axis=1
        )
        blocked |= (no_chief & (reach < 1.0))[rays.group]
        status = np.where(blocked, RayStatus.UNREACHABLE, RayStatus.NOT_CONVERGED)
        return np.where(rays.solved, RayStatus.SOLVED, status)

    def _helpers(self, rays: RayBundle) -> RayBundle | None:
        """Solved rays at the calibration points, for small groups with lost rays.

        A small group has few solved rays to start from. With these, a ray does not
        depend on the others of the request.

        Args:
            rays: The rays of the call.

        Returns:
            RayBundle | None: The rays, or nothing if no group needs them.
        """
        num_groups = len(rays.maps)
        num_rays = np.bincount(rays.group, minlength=num_groups)
        lost = np.bincount(rays.group[~rays.solved], minlength=num_groups) > 0
        lost &= np.isfinite(rays.maps["chief"][:, 0])
        groups = np.flatnonzero(lost & (num_rays < self._fit_points.shape[1]))
        if not len(groups):
            return None
        limits = _fit_limits(rays.solver, rays.limits)
        helpers = self._rays_at_fit_points(groups, rays.maps, rays.solver, limits)
        helpers.start()
        return helpers


def _fit_limits(solver: StopSolver, limits: AimingLimits) -> AimingLimits:
    """Limits for rays that only supply starting values for others."""
    enough = max(_FIT_ACCURACY * to_float(solver.stop.radius), limits.refine)
    return AimingLimits(accept=enough, refine=enough)


def _group_rays(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group the rays that share a pupil map.

    Args:
        field: ``(Hx, Hy, wavelength)`` of the rays, shape ``(3, num_rays)``.

    Returns:
        tuple: The same for each group, shape ``(num_groups, 3)``, and the index
        of the group of each ray.
    """
    field = field.T.astype(float) + 0.0  # -0.0 and 0.0 are the same field
    if (field == field[0]).all():
        return field[:1], np.zeros(len(field), dtype=int)
    groups, group = np.unique(field, axis=0, return_inverse=True)
    return groups, group.reshape(-1)


def _linear_maps(
    field: np.ndarray, calibration: Calibration, solver: StopSolver
) -> np.ndarray:
    """Pupil maps from the chief and edge rays alone."""
    maps = np.zeros(len(field), dtype=PUPIL_MAP)
    maps["field"] = field
    maps["chief"] = calibration.chief.T
    maps["chief_offset"] = calibration.chief_offset.T
    maps["coefficients"] = linear_coefficients(calibration.linear_map)
    maps["radius"] = to_float(solver.stop.radius)
    determinant = np.linalg.det(np.moveaxis(calibration.linear_map, -1, 0))
    # The sign at the chief ray, or that of the whole pupil if it is unknown.
    sign = calibration.fold_sign
    maps["fold_sign"] = np.where(sign != 0.0, sign, np.sign(determinant))
    return maps
