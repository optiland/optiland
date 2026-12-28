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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland._epoch import evaluation_epoch
from optiland.paraxial_path import paraxial_seed_scope
from optiland.rays.ray_aiming._chief_scan import scan_chief
from optiland.rays.ray_aiming._stop_solver import (
    StopSolver,
    _no_graph,
    _to_backend,
    _to_numpy,
    newton_step,
)
from optiland.rays.ray_aiming.pupil_map import to_float
from optiland.utils import solve_2x2

if TYPE_CHECKING:
    from collections.abc import Sequence

# Normalized pupil coordinates of the edge rays: east, west, north, south.
_EDGE_PROBES = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
# Limits of the continuation, per field.
_MAX_STEPS = 150
_MIN_STEP = 1e-4
_LONGEST_STEPS = (1.0, 0.2, 0.05)
# A step of the continuation only seeds the next one, so it may be inexact (mm).
_STEP_TOL = 1e-4
# A chief ray with a smaller miss, in stop radii, takes no further step.
_EXACT = 1e-11
# How much a failed step shrinks. Not one half: simple fractions of a round field
# angle can hit 90 degrees, where the paraxial launch is singular.
_STEP_CUT = 0.7
# Step lengths that one trace tries at once, relative to the longest allowed.
_STEP_TRIALS = tuple(_STEP_CUT**k for k in range(12))
# Largest factor between the pupil areas of a field and of the axis, apart from the
# foreshortening of the stop. Real pupils stay within a factor of about 5, up to 210
# degrees.
_MAX_AREA_RATIO = 100.0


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
        end = self._solver.newton(
            seed,
            self._wavelength[rows],
            np.zeros((2, len(rows))),
            _EXACT * to_float(self._solver.stop.radius),
        )
        hit = end.miss < self._solver.tol
        found = self._keep(rows[hit], [v[..., hit] for v in end[:4]], strategy)
        # The rest gets a line search. It cannot move a seed that does not reach the
        # stop, but would spend much time on it.
        rest = np.isfinite(end.miss) & (self._strategy[rows] == "failed")
        rows, seed = rows[rest], seed[:, rest]
        if not len(rows):
            return found
        launch, converged = self._solver.solve(seed, self._wavelength[rows])
        return self._accept(rows[converged], launch[:, converged], strategy) or found

    def _accept(self, rows: np.ndarray, launch: np.ndarray, strategy: str) -> bool:
        """Refine converged chief rays and keep the regular ones.

        The refinement is one Newton step with a new Jacobian. A miss below the
        tolerance can still be a large part of the image height of a near-axis
        chief ray, and the step removes what is left of the starting point.
        """
        if not len(rows):
            return False
        refined = self._solver.refine(launch, self._wavelength[rows])
        return self._keep(rows, refined, strategy)

    def _keep(
        self,
        rows: np.ndarray,
        exact: Sequence[np.ndarray],
        strategy: str,
    ) -> bool:
        """Record the regular ones of some exact chief rays. True if there are any.

        Args:
            rows: Indices of the chief rays.
            exact: What ``StopSolver.refine`` returns for them.
            strategy: How they were found.
        """
        if not len(rows):
            return False
        launch, miss, jacobian, determinant = exact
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
        most = _MAX_AREA_RATIO
        if self._solver.stop.is_inf:
            # Per area across the beam. The launch points move in a fixed plane,
            # which a beam past 90 degrees crosses from the other side.
            cosine = self._solver.across_beam(self._seed[:, rows])[1]
            determinant = determinant / cosine
            # A stop in front of the lens sees a narrower beam at a wide field.
            most = most / np.abs(cosine)
        on_axis = determinant[(rows >= self._num_groups) & (determinant != 0.0)]
        if np.isfinite(on_axis).any():
            self._axis_determinant = on_axis[np.isfinite(on_axis)][0]
        ratio = determinant / self._axis_determinant
        return ~((ratio < 1.0 / _MAX_AREA_RATIO) | (ratio > most))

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
        for longest in _LONGEST_STEPS:
            self._march(longest)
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

    def _march(self, longest: float) -> None:
        """Follow the chief rays of the open fields from the axis outward.

        Each field keeps its own fraction ``t`` of the way and its own step, and
        all fields advance in the same solves. The start of a step extends a
        parabola through the last three offsets.

        Only a field that arrives is solved. The launch of an earlier step
        belongs to a smaller field and must never be returned for this one.

        A long step can land on another solution, which only shows on arrival.
        So the fields that did arrive are followed again in shorter steps.

        Args:
            longest: Longest step, as a fraction of the way.
        """
        solver = self._solver
        stepper = StopSolver(
            solver.optic, solver.stop, solver.max_iter, max(_STEP_TOL, solver.tol)
        )
        rows = self._open()
        if longest < _LONGEST_STEPS[0]:
            rows = rows[self._reach[rows] == 1.0]
        rows = rows[self._field[:, rows].any(axis=0)]
        axis = self._num_groups + np.searchsorted(
            self._wavelength[self._num_groups :], self._wavelength[rows]
        )
        # Newton's divided differences of the offset: value, slope and bend.
        path = np.zeros((3, 2, len(rows)))
        path[0] = np.nan_to_num(self._offset[:, axis])
        last = np.zeros(len(rows))
        t, step = np.zeros(len(rows)), np.full(len(rows), longest)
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
            launch, ok = stepper.solve(start, self._wavelength[rows[on]])
            on, length = on[ok], length[ok]
            new = self._solver.offset_of(seed[:, ok], launch[:, ok])
            slope = (new - path[0][:, on]) / length
            bend = (slope - path[1][:, on]) / (length + last[on])
            path[..., on] = new, slope, bend
            last[on] = length
            # Exactly 1 on arrival, whatever the rounding of the sum.
            t[on] = np.where(length < 1.0 - t[on], t[on] + length, 1.0)
            step[on] = np.minimum(2.0 * length, longest)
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
        rows = self._open()
        for row in rows[rows < self._num_groups]:
            if self._strategy[row] != "failed":
                continue
            launch = scan_chief(
                self._solver,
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
            chief, jacobian = (
                np.repeat(v[:, rows], num_edges, axis=1)
                for v in (self._launch, self._jacobian)
            )
            sign = np.repeat(self._fold_sign[rows], num_edges)
            target = np.tile(np.transpose(_EDGE_PROBES) * radius, len(rows))
            bound = self._solver.stop.param.bind(*_to_backend(chief))
            J11, J12, J21, J22 = jacobian
            start = newton_step(jacobian, J11 * J22 - J12 * J21, -target)
            # Without a slope at the chief ray, start from the chief ray itself.
            start = np.where(np.isfinite(start), start, 0.0)
            end = self._solver.newton(
                _to_numpy(bound.launch(*_to_backend(start))),
                np.repeat(self._wavelength[rows], num_edges),
                target,
                self._solver.tol,
            )
            # A ray from behind a fold would tilt the map.
            ok = (end.miss < self._solver.tol) & (end.determinant * sign >= 0.0)
            found = np.where(ok, end.launch, np.nan)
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
