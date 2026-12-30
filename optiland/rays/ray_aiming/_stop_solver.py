"""The solver of ray aiming for launch states held as NumPy arrays.

:class:`StopSolver` traces rays to the aperture stop and solves for the launches
that hit given points there. The calibration and the solve of the requested rays
share it.

Kramer Harrison, 2026
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

import optiland.backend as be
from optiland.backend._torch import loaded_torch
from optiland.rays import RealRays
from optiland.rays.ray_aiming._solve_state import StopTarget
from optiland.rays.ray_aiming._stop_trace import trace_to_stop
from optiland.rays.ray_aiming.iterative import IterativeRayAimer
from optiland.utils import machine_eps, solve_2x2

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.rays.ray_aiming._aiming_call import AimingCall, AimingStop


# Newton steps of one ray, with a new Jacobian each.
_MAX_NEWTON_STEPS = 8
# A Newton step helps if it leaves less than this part of the miss.
_SLOW = 0.25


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


def newton_step(
    jacobian: np.ndarray, determinant: np.ndarray, error: np.ndarray
) -> np.ndarray:
    """Change of the launch parameters that takes away ``error`` on the stop."""
    J11, J12, J21, J22 = jacobian
    x, y = error
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([J12 * y - J22 * x, J21 * x - J11 * y]) / determinant


class NewtonResult(NamedTuple):
    """Rays after :meth:`StopSolver.newton`, one entry per ray in the last axis.

    Attributes:
        launch: Launch states.
        miss: Distance to the target in mm. NaN for a ray that does not arrive.
        jacobian: See :meth:`StopSolver.measure`.
        determinant: See :meth:`StopSolver.measure`.
        start_miss: Distance to the target before the first step.
        steps: Number of steps tried.
    """

    launch: np.ndarray
    miss: np.ndarray
    jacobian: np.ndarray
    determinant: np.ndarray
    start_miss: np.ndarray
    steps: np.ndarray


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
        self._wavelengths: dict[tuple[int, float], Any] = {}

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

    def moved(self, launch: np.ndarray, offset: np.ndarray) -> np.ndarray:
        """Launch states at some launch parameters around ``launch``.

        Args:
            launch: Launch states, shape ``(6, num_rays)``.
            offset: Launch parameters ``(xi, eta)``, shape ``(2, num_rays)``, or
                ``(2, k, num_rays)`` for ``k`` positions around each launch.

        Returns:
            np.ndarray: Shape ``(6, num_rays)`` or ``(6, k * num_rays)``, with all
            rays of the first position first.
        """
        bound = self.stop.param.bind(*_to_backend(launch))
        new = np.empty((6, *offset.shape[1:]))
        for entry, value in zip(new, bound.launch(*_to_backend(offset)), strict=True):
            entry[...] = be.to_numpy(value)
        return new.reshape(6, -1)

    def stop_point(self, launch: np.ndarray, wavelength: np.ndarray) -> np.ndarray:
        """Where rays land on the stop, in local coordinates, shape ``(2, n)``.

        NaN for a ray that does not arrive.
        """
        stop = self.stop
        wavelength = self._shared_wavelength(wavelength)
        launch = _to_backend(launch)
        rays = RealRays(*launch, be.ones_like(launch[0]), wavelength)
        rays.w = wavelength  # The constructor makes a copy.
        trace_to_stop(self.optic, rays, 1 if stop.is_inf else 0, stop.stop_idx)
        return _to_numpy(self._get_local_stop_coords(rays, stop.stop_idx))

    def _shared_wavelength(self, wavelength: np.ndarray) -> Any:
        """The wavelengths as a backend array, the same one for equal values.

        In an evaluation epoch, a material looks up the index for each new array. For
        small traces these lookups take as long as the trace itself.
        """
        key = len(wavelength), wavelength[0]
        if not (wavelength == wavelength[0]).all():
            return be.array(wavelength)
        if key not in self._wavelengths:
            self._wavelengths[key] = be.array(wavelength)
        return self._wavelengths[key]

    def stop_miss(self, launch: np.ndarray, wavelength: np.ndarray) -> np.ndarray:
        """Distance of rays from the stop centre. NaN if a ray does not arrive."""
        return np.hypot(*self.stop_point(launch, wavelength))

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

    def newton(
        self,
        launch: np.ndarray,
        wavelength: np.ndarray,
        target: np.ndarray,
        enough: float,
    ) -> NewtonResult:
        """Newton steps with the Jacobian of each ray, one trace per step.

        This is faster than :meth:`solve`, but has no line search. A ray that a step
        hardly helps, for example close to a fold, stops there.

        Args:
            launch: Launch states to start from, shape ``(6, num_rays)``.
            wavelength: Wavelength of each ray.
            target: Local stop coordinates to hit, shape ``(2, num_rays)``.
            enough: A ray with a smaller miss takes no further step, in mm.

        Returns:
            NewtonResult: The best launch states.
        """
        launch = launch.copy()
        point, jacobian, determinant = self.measure(launch, wavelength, target)
        error = point - target
        miss = np.hypot(*error)
        start_miss, steps = miss.copy(), np.zeros(len(miss), dtype=int)
        on = np.arange(len(wavelength))
        for _ in range(_MAX_NEWTON_STEPS):
            on = on[(miss[on] > enough) & np.isfinite(determinant[on])]
            if not len(on):
                break
            step = newton_step(jacobian[:, on], determinant[on], error[:, on])
            trial = self.moved(launch[:, on], step)
            point, *slope = self.measure(trial, wavelength[on], target[:, on])
            new_error = point - target[:, on]
            new_miss = np.hypot(*new_error)
            steps[on] += 1
            helped = new_miss < _SLOW * miss[on]
            better = new_miss < miss[on]
            to = on[better]
            launch[:, to], error[:, to] = trial[:, better], new_error[:, better]
            jacobian[:, to], determinant[to] = (v[..., better] for v in slope)
            miss[to] = new_miss[better]
            on = on[helped]
        return NewtonResult(launch, miss, jacobian, determinant, start_miss, steps)

    def refine(
        self,
        launch: np.ndarray,
        wavelength: np.ndarray,
        target: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Take one more Newton step, with a new Jacobian.

        Args:
            launch: Launch states, shape ``(6, num_rays)``.
            wavelength: Wavelength of each ray.
            target: As for :meth:`solve`.

        Returns:
            tuple: The launch states, their miss, the Jacobian
            ``(J11, J12, J21, J22)`` of the stop point with respect to the launch,
            and its determinant, NaN where the Jacobian could not be measured.
        """
        if target is None:
            target = np.zeros((2, len(wavelength)))
        point, jacobian, determinant = self.measure(launch, wavelength, target)
        error = point - target
        lost = np.isnan(determinant)
        if lost.any():
            stop = self.stop
            paraxial = self._mean_paraxial_jacobian(
                be.array(wavelength), stop.stop_idx, stop.is_inf
            )
            jacobian[:, lost] = paraxial * np.array([[1.0], [0.0], [0.0], [1.0]])
        step = solve_2x2(*_to_backend(jacobian), *_to_backend(error))
        bound = self.stop.param.bind(*_to_backend(launch))
        refined = _to_numpy(bound.launch(-step.x1, -step.x2))

        miss = np.hypot(*error)
        refined_miss = np.hypot(*(self.stop_point(refined, wavelength) - target))
        better = refined_miss < miss
        return (
            np.where(better, refined, launch),
            np.where(better, refined_miss, miss),
            jacobian,
            determinant,
        )

    def measure(
        self, launch: np.ndarray, wavelength: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stop points of some rays and their Jacobian, all from one trace.

        The Jacobian is that of the iterative aimer: central differences with its
        step. Most of the time of a small trace does not depend on the number of
        rays, so the ray itself goes in the same trace as its four neighbours.

        Args:
            launch: Launch states, shape ``(6, num_rays)``.
            wavelength: Wavelength of each ray.
            target: Local stop coordinates to hit. Their size sets the step of the
                finite differences.

        Returns:
            tuple: The stop points, NaN for a ray that does not arrive, the entries
            ``(J11, J12, J21, J22)`` with respect to the launch, and the
            determinant. The last two are NaN where a neighbour does not arrive.
        """
        scale = self._fd_step_scale(self.stop.is_inf, *_to_backend(target))
        step = machine_eps(be.zeros(1)) ** (1.0 / 3.0) * scale
        num_rays = launch.shape[1]
        offset = step * np.array([[0, 1, -1, 0, 0], [0, 0, 0, 1, -1]])
        probes = self.moved(launch, np.repeat(offset[..., None], num_rays, axis=2))
        points = self.stop_point(probes, np.tile(wavelength, 5))
        points = points.reshape(2, 5, num_rays)
        slope = (points[:, [1, 3]] - points[:, [2, 4]]) / (2.0 * step)
        jacobian = slope.reshape(4, num_rays)
        J11, J12, J21, J22 = jacobian
        return points[:, 0], jacobian, J11 * J22 - J12 * J21

    def with_derivative(
        self, call: AimingCall, launch: tuple, solved: np.ndarray
    ) -> tuple:
        """Give solved launch states the derivative of the exact solution.

        Does nothing unless PyTorch records a graph.

        Args:
            call: The request, with its graph.
            launch: Launch states of all rays, as arrays of the active backend.
            solved: Which rays are solved. The others get no derivative.
        """
        torch = loaded_torch()
        if torch is None or be.get_backend() != "torch" or not torch.is_grad_enabled():
            return launch
        # What a launch cannot choose, such as the object point, depends on the
        # system. The paraxial chief ray of the same field supplies that part.
        zero = be.zeros(len(solved))
        seed = self._paraxial_aimer.aim_rays(
            (call.Hx, call.Hy), call.wavelengths, (zero, zero)
        )
        radius = self.stop.radius
        target = StopTarget(
            call.wavelengths,
            self.stop.stop_idx,
            self.stop.is_inf,
            call.Px * radius,
            call.Py * radius,
            self.stop.param,
        )
        return self._implicit_correction(seed, launch, be.array(solved), target)
