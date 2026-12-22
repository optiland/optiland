"""What one ray aiming solve works on, and how far it has come.

:class:`StopTarget` is the problem: which rays must hit which points of the
stop. It does not change during a solve. :class:`SolveState` is the progress of
the solve. It holds the arithmetic that needs no traced ray, and
``IterativeRayAimer`` runs the phases that trace.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.rays.ray_aiming.parameterization import SolveReport
from optiland.utils import machine_eps, solve_2x2

if TYPE_CHECKING:
    from optiland.rays.ray_aiming.parameterization import (
        BoundLaunch,
        LaunchParameterization,
    )
    from optiland.utils import LinearSolve2x2Result


def max_abs_residual(ex: Any, ey: Any) -> float:
    """Max-abs stop residual over rays, ignoring NaN (inf if all NaN)."""
    values = np.concatenate(
        [np.abs(be.to_numpy(ex)).reshape(-1), np.abs(be.to_numpy(ey)).reshape(-1)]
    )
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else float("inf")


@dataclass(frozen=True)
class StopTarget:
    """The problem of one solve: the stop points to hit, and how.

    The seed rays are not part of it. The solver gets them separately.

    Attributes:
        wavelengths: Wavelengths of the rays in microns.
        stop_idx: Index of the stop surface.
        is_inf: Whether the object is at infinity.
        tx, ty: Target of each ray in the local coordinates of the stop.
        param: The two launch parameters that the solve may change.
    """

    wavelengths: Any
    stop_idx: int
    is_inf: bool
    tx: Any
    ty: Any
    param: LaunchParameterization


@dataclass(frozen=True)
class AcceptedStep:
    """What the line search accepted, one entry per active ray.

    Attributes:
        d_xi, d_eta: The step. Zero for a ray that found no improvement.
        ex, ey: Miss distance at the stop after the step.
        rejected: Rays that found no improvement.
    """

    d_xi: Any
    d_eta: Any
    ex: Any
    ey: Any
    rejected: Any


@dataclass
class SolveState:
    """The progress of one solve. All arrays have one entry per ray.

    Attributes:
        bound: The launch parameterization, bound to the seed rays.
        xi, eta: Current launch parameters. Zero is the seed.
        ex, ey: Current miss distance at the stop.
        jacobian: ``(J11, J12, J21, J22)`` of the stop point with respect to
            ``(xi, eta)``.
        step_scale: Characteristic size of ``xi`` and ``eta``.
        fallback_used: Whether a paraxial Jacobian replaced a measured one.
        had_initial_nan: Whether a seed ray did not reach the stop.
        seed_residual: Largest miss distance of the seed.
        jacobian_refreshes: How often a Jacobian was measured again.
        extra_steps: How many steps may still be taken after all rays have
            converged.
        hopeless: Rays whose Jacobian stayed ill-conditioned even after a
            refresh and the paraxial substitution. They are held (zero step)
            without another repair in each iteration.
        stalled: Rays whose line search accepted no step. Their state and
            Jacobian are then unchanged, so every later iteration would repeat
            the same rejected trial steps. Holding them does not change the
            result and saves up to ``_MAX_BACKTRACK`` traces per iteration.
    """

    bound: BoundLaunch
    xi: Any
    eta: Any
    ex: Any
    ey: Any
    jacobian: tuple
    step_scale: float
    fallback_used: bool
    had_initial_nan: bool = field(init=False)
    seed_residual: float = field(init=False)
    jacobian_refreshes: int = field(init=False, default=0)
    extra_steps: int = field(init=False, default=0)
    hopeless: Any = field(init=False)
    stalled: Any = field(init=False)

    def __post_init__(self) -> None:
        """Record how good the seed is; no ray is given up yet."""
        self.had_initial_nan = bool(
            be.any(be.isnan(self.ex)) or be.any(be.isnan(self.ey))
        )
        self.seed_residual = max_abs_residual(self.ex, self.ey)
        self.hopeless = be.zeros(self.num_rays) > 0.0
        self.stalled = be.zeros(self.num_rays) > 0.0

    @property
    def num_rays(self) -> int:
        """Number of rays in the solve."""
        return len(self.bound.x0)

    def start_iteration(self, tol_sq: float) -> Any | None:
        """Indices of the rays to work on, or None when the solve is over.

        It is over when each ray has converged, is lost (NaN) or has stalled.
        When all rays have converged and an extra step is left, this uses up
        that step and gives all rays that have not stalled.
        """
        error_sq = self.ex**2 + self.ey**2
        converged = error_sq < tol_sq
        if be.all(converged):
            if self.extra_steps <= 0 or not be.any(error_sq > 0.0):
                return None
            # Refine once more: a miss below the tolerance can still
            # matter, e.g. for a near-axis chief ray. A zero miss cannot
            # improve and would only cost the rejected line search.
            self.extra_steps -= 1
            converged = be.zeros(self.num_rays) > 0.0
        stuck = be.logical_or(
            be.logical_or(converged, be.isnan(error_sq)), self.stalled
        )
        if be.all(stuck):
            return None
        active = be.logical_and(~converged, be.logical_not(self.stalled))
        return be.arange_indices(self.num_rays)[active]

    def solve_newton(self, active: Any) -> LinearSolve2x2Result:
        """Solve ``J s = e`` for the active rays. The Newton step is ``-s``.

        The solve is scale-invariant and conditioning-aware. It keeps the sign
        of the determinant (never clamped to an arbitrary positive value), so
        the step direction cannot be silently reversed.
        """
        J11, J12, J21, J22 = (entry[active] for entry in self.jacobian)
        return solve_2x2(J11, J12, J21, J22, self.ex[active], self.ey[active])

    def replace_jacobian(self, rays: Any, entries: tuple) -> None:
        """Set the four Jacobian entries of some rays."""
        jacobian = tuple(be.copy(entry) for entry in self.jacobian)
        for entry, new in zip(jacobian, entries, strict=True):
            entry[rays] = new
        self.jacobian = jacobian

    def advance(self, active: Any, step: AcceptedStep) -> None:
        """Take the accepted step, and learn the Jacobian from it."""
        self._broyden_update(active, step)

        self.stalled = be.copy(self.stalled)
        self.stalled[active] = step.rejected

        xi, eta, ex, ey = (be.copy(v) for v in (self.xi, self.eta, self.ex, self.ey))
        xi[active] += step.d_xi
        eta[active] += step.d_eta
        ex[active] = step.ex
        ey[active] = step.ey
        self.xi, self.eta, self.ex, self.ey = xi, eta, ex, ey

    def _broyden_update(self, active: Any, step: AcceptedStep) -> None:
        """Rank-1 update ``J += (y - J s) s^T / (s^T s)`` with the step ``s``."""
        J11, J12, J21, J22 = (entry[active] for entry in self.jacobian)
        dx, dy = step.d_xi, step.d_eta

        # y - J s: the change of the error that J did not predict.
        Rx = (step.ex - self.ex[active]) - (J11 * dx + J12 * dy)
        Ry = (step.ey - self.ey[active]) - (J21 * dx + J22 * dy)

        # Norm sq of step s. The update is skipped entirely for a
        # zero/unaccepted step (the line search committed nothing) or a
        # step at round-off level relative to the local parameter scale
        # -- dividing such a step's residual by its vanishing norm would
        # amplify pure noise into J. The floor is dtype- and
        # scale-aware: |s| <= eps_mach * max(S, |xi|, |eta|) is
        # indistinguishable from rounding of the parameters themselves.
        norm_sq = dx**2 + dy**2
        step_ref = be.maximum(
            be.maximum(be.abs(self.xi[active]), be.abs(self.eta[active])),
            self.step_scale,
        )
        do_update = norm_sq > (machine_eps(dx) * step_ref) ** 2
        safe_norm_sq = be.where(do_update, norm_sq, be.ones_like(norm_sq))
        zero = be.zeros_like(norm_sq)

        def corrected(entry: Any, residual: Any, component: Any) -> Any:
            change = residual * component / safe_norm_sq
            return entry + be.where(do_update, change, zero)

        entries = (
            corrected(J11, Rx, dx),
            corrected(J12, Rx, dy),
            corrected(J21, Ry, dx),
            corrected(J22, Ry, dy),
        )
        self.replace_jacobian(active, entries)

    def result(self, tol_sq: float, iterations: int) -> tuple:
        """Launch state, convergence mask, seed NaN flag and report."""
        converged = self.ex**2 + self.ey**2 < tol_sq
        converged_mask = be.to_numpy(converged).reshape(-1)
        report = SolveReport(
            seed_residual=self.seed_residual,
            final_residual=max_abs_residual(self.ex, self.ey),
            converged=bool(be.all(converged)),
            iterations=iterations,
            num_rays=self.num_rays,
            num_converged=int(converged_mask.sum()),
            fallback_used=self.fallback_used,
            jacobian_refreshes=self.jacobian_refreshes,
            converged_mask=converged_mask,
        )
        launch = self.bound.launch(self.xi, self.eta)
        return *launch, converged, self.had_initial_nan, report
