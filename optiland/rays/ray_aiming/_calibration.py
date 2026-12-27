"""Batched calibration of ray aiming.

Real ray aiming starts from a few exact rays per group, where a group is one
field at one wavelength: the chief ray and four rays at the edge of the stop.
:class:`BatchCalibration` solves them for all groups together, so its cost
depends on the number of solves and hardly on the number of groups.

Everything here runs without a graph, and the results are plain NumPy arrays.
They are starting values for the solve of the requested rays, and that solve
supplies the derivative.

Kramer Harrison, 2026
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland._epoch import evaluation_epoch
from optiland.backend._torch import loaded_torch
from optiland.paraxial_path import paraxial_seed_scope
from optiland.rays.ray_aiming._solve_state import StopTarget
from optiland.rays.ray_aiming.iterative import IterativeRayAimer
from optiland.rays.ray_aiming.pupil_map import to_float
from optiland.rays.ray_aiming.robust import (
    _EDGE_PROBES,
    RobustRayAimer,
    _relaxed_tolerance,
)
from optiland.utils import solve_2x2

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.rays.ray_aiming._aiming_call import AimingStop

# Limits of the continuation, per field.
_MAX_STEPS = 150
_MIN_STEP = 1e-4
# A step of the continuation only seeds the next one, so it may be inexact (mm).
_STEP_TOL = 1e-4
# How much a failed step shrinks. Not one half: simple fractions of a round field
# angle can hit 90 degrees, where the paraxial launch is singular.
_STEP_CUT = 0.7
# Step lengths that one trace tries at once, relative to the longest allowed.
_STEP_TRIALS = _STEP_CUT ** np.arange(12)
# Largest factor between the pupil areas of a field and of the axis. Real pupils
# stay within a factor of about 5, up to 210 degrees.
_MAX_AREA_RATIO = 100.0


def _no_graph() -> contextlib.AbstractContextManager:
    """Context in which PyTorch records no graph. Does nothing on NumPy."""
    if be.get_backend() == "torch":
        return loaded_torch().no_grad()
    return contextlib.nullcontext()


def _to_numpy(values: tuple) -> np.ndarray:
    """A tuple of 1-D backend arrays as one array with a row per entry."""
    return np.stack([be.to_numpy(v).reshape(-1) for v in values])


def _to_backend(values: np.ndarray) -> tuple:
    """Inverse of :func:`_to_numpy`."""
    return tuple(be.array(v) for v in values)


@dataclass(frozen=True)
class Calibration:
    """Solved chief and edge rays of ``n`` groups. All entries are NumPy arrays.

    Attributes:
        chief: Chief launch states ``(x, y, z, L, M, N)``, shape ``(6, n)``.
            NaN for a group whose chief ray was not solved.
        chief_offset: How far each chief ray is from its paraxial seed, shape
            ``(2, n)``. A later calibration of the same fields can start here.
        converged: Whether the chief ray of the group was solved.
        edges: Launch states of the edge rays, shape ``(6, n, 4)``, in the order
            of ``_EDGE_PROBES``. NaN where not solved.
        edges_converged: Which edge rays were solved, shape ``(n, 4)``.
        linear_map: ``d(xi, eta) / d(stop x, stop y)`` around the chief ray, with
            the stop coordinates in units of the stop radius, shape
            ``(2, 2, n)``.
        fold_sign: Sign of the determinant of ``d(stop) / d(xi, eta)`` at the
            chief ray. Zero where it could not be measured.
        strategy: How each chief ray was found, in the words of
            ``RobustFieldReport.chief_seed_strategy``.
        chief_miss: Distance between the chief ray and the stop centre in mm.
            For an unsolved group, that of its paraxial seed: NaN says that not
            even the seed reaches the stop.
        reach: Fraction of the field up to which the chief ray could be followed
            from the axis. One for a solved group.
    """

    chief: np.ndarray
    chief_offset: np.ndarray
    converged: np.ndarray
    edges: np.ndarray
    edges_converged: np.ndarray
    linear_map: np.ndarray
    fold_sign: np.ndarray
    strategy: list[str]
    chief_miss: np.ndarray
    reach: np.ndarray


class StopSolver(IterativeRayAimer):
    """The solver of the iterative aimer, for launches held as NumPy arrays.

    All launch states have shape ``(6, n)``: ``(x, y, z, L, M, N)`` of ``n`` rays.
    """

    def __init__(self, optic: Optic, stop: AimingStop, max_iter: int, tol: float):
        """Set up the solver.

        Args:
            optic: The optical system.
            stop: Its aperture stop, in the present state of the system.
            max_iter: Maximum number of iterations of one solve.
            tol: Largest miss at the stop of a converged ray in mm.
        """
        super().__init__(optic, max_iter=max_iter, tol=tol)
        self.stop = stop

    def paraxial_seed(self, field: np.ndarray) -> np.ndarray:
        """Paraxial chief rays of some fields."""
        zero = be.zeros(field.shape[1])
        return _to_numpy(
            self._paraxial_aimer.aim_rays(_to_backend(field), None, (zero, zero))
        )

    def across_beam(self, seed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Radial direction of the field and cosine to the entry axis, per ray."""
        u, v = np.array(self.stop.param.u), np.array(self.stop.param.v)
        direction = seed[3:]
        radial = np.stack([u @ direction, v @ direction])
        size = np.hypot(*radial)
        return radial / np.where(size > 0.0, size, 1.0), np.cross(u, v) @ direction

    def launch_at(self, seed: np.ndarray, offset: np.ndarray) -> np.ndarray:
        """Launch states that are displaced from their paraxial seeds.

        For an object at infinity, ``offset`` is measured across the beam and not
        in the launch plane. The plane is oblique to the beam, so a small shift
        of the real pupil becomes a large shift in the plane at a wide field, and
        an infinite one at 90 degrees. Across the beam it changes slowly with the
        field, which makes it the quantity to carry from field to field.
        """
        if self.stop.is_inf:
            radial, cosine = self.across_beam(seed)
            along = (radial * offset).sum(axis=0)
            offset = offset + radial * along * (1.0 / cosine - 1.0)
        bound = self.stop.param.bind(*_to_backend(seed))
        return _to_numpy(bound.launch(*_to_backend(offset)))

    def offset_of(self, seed: np.ndarray, launch: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`launch_at`."""
        bound = self.stop.param.bind(*_to_backend(seed))
        offset = _to_numpy(bound.project(*_to_backend(launch)))
        if self.stop.is_inf:
            radial, cosine = self.across_beam(seed)
            along = (radial * offset).sum(axis=0)
            offset = offset + radial * along * (cosine - 1.0)
        return offset

    def stop_miss(self, launch: np.ndarray, wavelength: np.ndarray) -> np.ndarray:
        """Distance of rays from the stop centre. NaN if a ray does not arrive."""
        stop = self.stop
        rays = self._trace_subset(
            *_to_backend(launch), be.array(wavelength), stop.stop_idx, stop.is_inf
        )
        x, y = self._get_local_stop_coords(rays, stop.stop_idx)
        return np.hypot(*_to_numpy((x, y)))

    def solve(
        self,
        seed: np.ndarray,
        wavelength: np.ndarray,
        target: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One batched solve. Returns the launch states and what converged.

        Args:
            seed: Start of each ray, shape ``(6, num_rays)``.
            wavelength: Wavelength of each ray.
            target: Local stop coordinates to hit, shape ``(2, num_rays)``. The
                stop centre when omitted.
        """
        if target is None:
            target = np.zeros((2, len(wavelength)))
        stop = self.stop
        *launch, converged, _, _ = self._solve_core(
            *_to_backend(seed),
            be.array(wavelength),
            stop.stop_idx,
            stop.is_inf,
            *_to_backend(target),
            param=stop.param,
        )
        return _to_numpy(launch), be.to_numpy(converged).reshape(-1)

    def refine(
        self, launch: np.ndarray, wavelength: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Take one more Newton step, with a new Jacobian, toward the stop centre.

        Returns:
            tuple: The launch states, their miss, the Jacobian
            ``(J11, J12, J21, J22)`` of the stop point with respect to the launch,
            and its determinant, NaN where the Jacobian could not be measured.
        """
        stop, zero = self.stop, be.zeros(len(wavelength))
        target = StopTarget(
            be.array(wavelength), stop.stop_idx, stop.is_inf, zero, zero, stop.param
        )
        state = self._start_solve(_to_backend(launch), target)
        measured = ~be.to_numpy(self._last_jacobian_fallback)
        step = state.solve_newton(slice(None))
        refined = _to_numpy(state.bound.launch(-step.x1, -step.x2))

        miss = np.hypot(*_to_numpy((state.ex, state.ey)))
        refined_miss = self.stop_miss(refined, wavelength)
        better = refined_miss < miss
        jacobian = _to_numpy(state.jacobian)
        J11, J12, J21, J22 = jacobian
        return (
            np.where(better, refined, launch),
            np.where(better, refined_miss, miss),
            jacobian,
            np.where(measured, J11 * J22 - J12 * J21, np.nan),
        )


class ChiefScan(RobustRayAimer):
    """The wide scan of the robust aimer, for one chief ray."""

    def scan(
        self, stop: AimingStop, seed: np.ndarray, wavelength: float, field: np.ndarray
    ) -> np.ndarray | None:
        """Search a wide line of launches through ``seed``.

        Returns:
            np.ndarray | None: The launch, shape ``(6, 1)``, if one was found.
        """
        zero = be.zeros(1)
        found = self._scan_chief(
            *_to_backend(seed[:, None]),
            be.array([wavelength]),
            stop.stop_idx,
            zero,
            zero,
            stop.param,
            *field,
        )
        return None if found is None else np.array(found[0])[:, None]


class BatchCalibration:
    """Solves the chief and edge rays of many groups together.

    One object does one calibration. The chief ray of a group starts from, in
    this order: its offset in an earlier state of the system, the paraxial ray,
    and the nearest field that is solved. What remains is followed from the axis
    outward, and at last searched for by a wide scan.

    The start does not decide the result: each chief ray ends with a Newton step
    at the solution, and must belong to the same pupil as the chief ray of the
    axis (see :meth:`_regular`).
    """

    def __init__(
        self,
        solver: StopSolver,
        Hx: np.ndarray,
        Hy: np.ndarray,
        wavelengths: np.ndarray,
    ) -> None:
        """Set up the calibration of one group per entry of the arrays.

        Args:
            solver: Solver for the present state of the system.
            Hx: Normalized x field coordinates.
            Hy: Normalized y field coordinates.
            wavelengths: Wavelengths in microns.
        """
        self._solver = solver
        self._num_groups = len(Hx)
        # The axis is solved along with the fields, once per wavelength: the
        # continuation starts there, and it shows what a regular pupil looks like.
        axis = np.unique(wavelengths)
        self._field = np.pad(np.stack([Hx, Hy]), ((0, 0), (0, len(axis))))
        self._wavelength = np.concatenate([wavelengths, axis])

        n = len(self._wavelength)
        self._launch = np.full((6, n), np.nan)
        self._offset = np.full((2, n), np.nan)
        self._jacobian = np.full((4, n), np.nan)
        self._fold_sign = np.zeros(n)
        self._miss = np.full(n, np.nan)
        self._reach = np.zeros(n)
        self._strategy = np.full(n, "failed", dtype=object)
        # The solved field that each field has started from last.
        self._last_start = np.full(n, -1)
        # Determinant of d(stop) / d(launch) on the axis, NaN while unknown.
        self._axis_determinant = np.nan

    def run(self, earlier_offset: np.ndarray | None = None) -> Calibration:
        """Solve all groups.

        Args:
            earlier_offset: ``chief_offset`` of the same groups from an earlier
                state of the system, with NaN where there is none.

        Returns:
            Calibration: The result. A group that cannot be solved is reported
            there and raises no error.

        Raises:
            ValueError: If the optic has no paraxial chief ray for a field, for
                example at a field angle of exactly 90 degrees.
        """
        # The system does not change in here, so its indices and paraxial values
        # are computed once and not in each trace.
        epoch = evaluation_epoch((self._solver.optic,))
        with _no_graph(), paraxial_seed_scope(), epoch:
            self._seed = self._solver.paraxial_seed(self._field)
            self._solve_chiefs(earlier_offset)
            return self._solve_edges()

    def _attempt(self, rows: np.ndarray, seed: np.ndarray, strategy: str) -> bool:
        """Solve some chief rays and keep the good ones. True if there are any."""
        if not len(rows):
            return False
        # The solver cannot move a seed that does not reach the stop, but it
        # would spend a full line search on it.
        alive = np.isfinite(self._solver.stop_miss(seed, self._wavelength[rows]))
        rows, seed = rows[alive], seed[:, alive]
        if not len(rows):
            return False
        launch, converged = self._solver.solve(seed, self._wavelength[rows])
        return self._accept(rows[converged], launch[:, converged], strategy)

    def _accept(self, rows: np.ndarray, launch: np.ndarray, strategy: str) -> bool:
        """Refine converged chief rays and keep the regular ones.

        The refinement is one Newton step with a new Jacobian. A miss below the
        tolerance can still be a large part of the image height of a near-axis
        chief ray, and the step removes what is left of the starting point.
        """
        if not len(rows):
            return False
        launch, miss, jacobian, determinant = self._solver.refine(
            launch, self._wavelength[rows]
        )
        regular = self._regular(rows, determinant)
        rows = rows[regular]
        self._launch[:, rows] = launch[:, regular]
        self._offset[:, rows] = self._solver.offset_of(
            self._seed[:, rows], self._launch[:, rows]
        )
        self._jacobian[:, rows] = jacobian[:, regular]
        self._fold_sign[rows] = np.sign(np.nan_to_num(determinant[regular]))
        self._miss[rows] = miss[regular]
        self._reach[rows] = 1.0
        self._strategy[rows] = strategy
        return bool(len(rows))

    def _regular(self, rows: np.ndarray, determinant: np.ndarray) -> np.ndarray:
        """Which chief rays belong to the same pupil as the one of the axis.

        A ray that hits the stop centre can still be a wrong solution: one behind
        a fold of the pupil, where the determinant has the other sign, or one
        that nearly grazes a surface, where the whole stop is filled from a tiny
        spot. A determinant that could not be measured (NaN) rejects nothing.
        """
        if self._solver.stop.is_inf:
            # Per area across the beam. The launch points move in a fixed plane,
            # which a beam past 90 degrees crosses from the other side.
            determinant = determinant / self._solver.across_beam(self._seed[:, rows])[1]
        on_axis = determinant[(rows >= self._num_groups) & (determinant != 0.0)]
        if np.isfinite(on_axis).any():
            self._axis_determinant = on_axis[np.isfinite(on_axis)][0]
        ratio = determinant / self._axis_determinant
        return ~((ratio < 1.0 / _MAX_AREA_RATIO) | (ratio > _MAX_AREA_RATIO))

    def _open(self) -> np.ndarray:
        """Indices of the chief rays that are not solved yet."""
        return np.flatnonzero(self._strategy == "failed")

    def _solve_chiefs(self, earlier_offset: np.ndarray | None) -> None:
        """Solve all chief rays, cheapest way first."""
        if earlier_offset is not None:
            # The axis has no earlier offset. It starts from the paraxial ray.
            offset = np.zeros_like(self._offset)
            offset[:, : self._num_groups] = earlier_offset
            rows = np.flatnonzero(np.isfinite(offset[0]))
            seed = self._solver.launch_at(self._seed[:, rows], offset[:, rows])
            self._attempt(rows, seed, "warm_map")
            self._start_from_nearest("warm_map")
        rows = self._open()
        self._attempt(rows, self._seed[:, rows], "direct_paraxial")
        self._start_from_nearest("warm_map")
        self._march()
        while self._start_from_nearest("marching"):
            pass
        self._scan()

    def _start_from_nearest(self, strategy: str) -> bool:
        """Start the open fields from the nearest solved one, once from each."""
        rows, solved = self._open(), np.flatnonzero(self._strategy != "failed")
        if not len(rows) or not len(solved):
            return False
        apart = self._field[:, rows, None] - self._field[:, None, solved]
        nearest = solved[np.argmin((apart**2).sum(axis=0), axis=1)]
        untried = nearest != self._last_start[rows]
        rows, nearest = rows[untried], nearest[untried]
        self._last_start[rows] = nearest
        seed = self._solver.launch_at(self._seed[:, rows], self._offset[:, nearest])
        return self._attempt(rows, seed, strategy)

    def _march(self) -> None:
        """Follow the chief rays of the open fields from the axis outward.

        Each field keeps its own fraction ``t`` of the way and its own step, and
        all fields advance in the same solves. The start of a step extends a
        parabola through the last three offsets.

        Only a field that arrives is solved. The launch of an earlier step
        belongs to a smaller field and must never be returned for this one.
        """
        rows = self._open()
        rows = rows[self._field[:, rows].any(axis=0)]
        axis = self._num_groups + np.searchsorted(
            self._wavelength[self._num_groups :], self._wavelength[rows]
        )
        # Newton's divided differences of the offset: value, slope and bend.
        path = np.zeros((3, 2, len(rows)))
        path[0] = np.nan_to_num(self._offset[:, axis])
        last = np.zeros(len(rows))
        t, step = np.zeros(len(rows)), np.ones(len(rows))
        for _ in range(_MAX_STEPS):
            on = np.flatnonzero((t < 1.0) & (step >= _MIN_STEP))
            if not len(on):
                break
            length, start, seed = self._longest_step(
                rows[on], t[on], step[on], last[on], path[..., on]
            )
            step[on] = length * _STEP_CUT
            alive = np.isfinite(start[0])
            on, length = on[alive], length[alive]
            start, seed = start[:, alive], seed[:, alive]
            if not len(on):
                continue
            with _relaxed_tolerance(self._solver, _STEP_TOL):
                launch, ok = self._solver.solve(start, self._wavelength[rows[on]])
            on, length = on[ok], length[ok]
            new = self._solver.offset_of(seed[:, ok], launch[:, ok])
            slope = (new - path[0][:, on]) / length
            bend = (slope - path[1][:, on]) / (length + last[on])
            path[..., on] = new, slope, bend
            last[on] = length
            # Exactly 1 on arrival, whatever the rounding of the sum.
            t[on] = np.where(length < 1.0 - t[on], t[on] + length, 1.0)
            step[on] = 2.0 * length
        self._reach[rows] = t
        done = rows[t >= 1.0]
        start = self._solver.launch_at(self._seed[:, done], path[0][:, t >= 1.0])
        self._attempt(done, start, "marching")

    def _longest_step(
        self,
        rows: np.ndarray,
        t: np.ndarray,
        step: np.ndarray,
        last: np.ndarray,
        path: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find how far each field can step so that its start reaches the stop.

        One trace tries several lengths, up to ``step``, for all fields. A start
        that only just arrives converges badly, so the next shorter one is taken.

        Args:
            rows: The fields.
            t: Fraction of the way behind each field.
            step: Longest step allowed.
            last: Length of the previous step.
            path: Divided differences of the offset at ``t``.

        Returns:
            tuple: The length of the step, its start (NaN if no length works; the
            length is then the shortest one) and the paraxial seed there.
        """
        length = np.minimum(np.multiply.outer(_STEP_TRIALS, step), 1.0 - t)
        shape = length.shape
        fields = self._field[:, None, rows] * (t + length)
        seed = self._solver.paraxial_seed(fields.reshape(2, -1))
        offset, slope, bend = path[:, :, None, :]
        moved = offset + length * (slope + (length + last) * bend)
        start = self._solver.launch_at(seed, moved.reshape(2, -1))
        wavelength = np.tile(self._wavelength[rows], shape[0])
        alive = np.isfinite(self._solver.stop_miss(start, wavelength)).reshape(shape)
        pick = np.arange(shape[1])
        longest = np.where(alive.any(axis=0), alive.argmax(axis=0), shape[0] - 1)
        shorter = np.minimum(longest + 1, shape[0] - 1)
        longest = np.where((longest > 0) & alive[shorter, pick], shorter, longest)
        start = np.where(alive, start.reshape(6, *shape), np.nan)
        return (
            length[longest, pick],
            start[:, longest, pick],
            seed.reshape(6, *shape)[:, longest, pick],
        )

    def _scan(self) -> None:
        """Search a wide line of launches for each field that is still open."""
        scanner = ChiefScan(self._solver.optic, self._solver.max_iter, self._solver.tol)
        rows = self._open()
        for row in rows[rows < self._num_groups]:
            if self._strategy[row] != "failed":
                continue
            launch = scanner.scan(
                self._solver.stop,
                self._seed[:, row],
                self._wavelength[row],
                self._field[:, row],
            )
            if launch is not None and self._accept(np.array([row]), launch, "scan"):
                self._start_from_nearest("scan")

    def _solve_edges(self) -> Calibration:
        """Solve the edge rays from the chief rays, and collect the result."""
        n, radius = self._num_groups, to_float(self._solver.stop.radius)
        num_edges = len(_EDGE_PROBES)
        converged = self._strategy[:n] != "failed"
        rows = np.flatnonzero(converged)
        edges = np.full((6, n, num_edges), np.nan)
        edges_converged = np.zeros((n, num_edges), dtype=bool)
        linear_map = np.full((2, 2, n), np.nan)
        if len(rows):
            chief = np.repeat(self._launch[:, rows], num_edges, axis=1)
            found, ok = self._solver.solve(
                chief,
                np.repeat(self._wavelength[rows], num_edges),
                np.tile(np.transpose(_EDGE_PROBES) * radius, len(rows)),
            )
            found[:, ~ok] = np.nan
            bound = self._solver.stop.param.bind(*_to_backend(chief))
            free = _to_numpy(bound.project(*_to_backend(found)))
            edges[:, rows] = found.reshape(6, -1, num_edges)
            edges_converged[rows] = ok.reshape(-1, num_edges)
            linear_map[:, :, rows] = self._linear_map(
                rows, free.reshape(2, -1, num_edges), radius
            )
        lost = np.flatnonzero(~converged)
        if len(lost):
            self._miss[lost] = self._solver.stop_miss(
                self._seed[:, lost], self._wavelength[lost]
            )
        return Calibration(
            chief=self._launch[:, :n],
            chief_offset=self._offset[:, :n],
            converged=converged,
            edges=edges,
            edges_converged=edges_converged,
            linear_map=linear_map,
            fold_sign=self._fold_sign[:n],
            strategy=self._strategy[:n].tolist(),
            chief_miss=self._miss[:n],
            reach=self._reach[:n],
        )

    def _linear_map(
        self, rows: np.ndarray, free: np.ndarray, radius: float
    ) -> np.ndarray:
        """Slope of the launch across the stop, from edge to edge.

        Where an edge ray is missing, the slope at the chief ray takes its place.
        """
        jacobian = _to_backend(self._jacobian[:, rows])
        one, zero = be.ones(len(rows)), be.zeros(len(rows))
        columns = []
        for low, high, axis in ((1, 0, (one, zero)), (3, 2, (zero, one))):
            across = (free[:, :, high] - free[:, :, low]) / 2.0
            slope = solve_2x2(*jacobian, *axis)
            at_chief = _to_numpy((slope.x1, slope.x2)) * radius
            columns.append(np.where(np.isfinite(across), across, at_chief))
        return np.stack(columns, axis=1)
