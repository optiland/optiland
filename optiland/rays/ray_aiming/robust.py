"""Robust Ray Aiming Module

This module implements the ``"robust"`` ray aiming mode. The solve itself is in
:class:`~optiland.rays.ray_aiming._engine.AimingEngine`: a few exact rays per
field give a pupil map, each requested ray starts from its map, and a trace of
its launch decides whether it is solved.

Here are the aimer that the rest of Optiland uses and the reports of its calls.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.rays.ray_aiming._engine import AimingEngine, RayStatus
from optiland.rays.ray_aiming._warnings import warn_lost_rays
from optiland.rays.ray_aiming.base import BaseRayAimer
from optiland.rays.ray_aiming.iterative import IterativeRayAimer
from optiland.rays.ray_aiming.parameterization import SolveReport
from optiland.rays.ray_aiming.registry import register_aimer

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.rays.ray_aiming._engine import AimedRays


@dataclass(frozen=True)
class RobustFieldReport:
    """Per-field outcome of one robust aiming call.

    Attributes:
        Hx, Hy: Normalized field coordinates of the group.
        wavelength: Wavelength of the group in micrometers.
        final_polish: :class:`SolveReport` of the solve of the group's rays.
            Its residuals are distances on the stop in mm. ``fallback_used``
            says that some rays were not solved from the pupil map and had to
            be moved along the stop from a solved ray.
        chief_seed_strategy: How the chief anchor was obtained --
            ``"initial_guess"`` (caller-supplied guess solved directly),
            ``"cached_map"`` (fresh cached map reused, no calibration),
            ``"warm_map"`` (chief solved from that of an earlier state of
            the system or of the nearest field),
            ``"direct_paraxial"`` (chief solved from the fresh paraxial
            seed), ``"marching"`` (field-marching fallback), ``"scan"``
            (transverse scan fallback) or ``"failed"``.
        used_cached_map: Whether a fresh cached pupil map was reused
            without recalibration.
        edge_probe_fallbacks: Number of the four edge rays of the calibration
            that were not solved. The slope at the chief ray replaces them.
        calibration_used: Whether a fresh chief-plus-probes calibration ran
            for this field.
        fallback_used: Whether any substitute strategy was used for this
            field: a failed caller-supplied guess, chief marching or scan,
            edge-probe fallbacks, or rays that were not solved from the
            pupil map.
        num_unreachable: Number of rays that cannot reach their target.
        num_not_converged: Number of rays on which the solver gave up.
        num_refolded: Number of solved rays that first hit their target from
            behind a fold of the pupil.
        map_order: Order of the pupil map. Zero for a linear map.
    """

    Hx: float
    Hy: float
    wavelength: float
    final_polish: SolveReport
    chief_seed_strategy: str
    used_cached_map: bool
    edge_probe_fallbacks: int
    calibration_used: bool
    fallback_used: bool
    num_unreachable: int = 0
    num_not_converged: int = 0
    num_refolded: int = 0
    map_order: int = 0


@dataclass(frozen=True)
class RobustSolveReport:
    """Aggregate outcome of one :meth:`RobustRayAimer.aim_rays` call.

    Robust aiming may return NaN for individual vignetted/unreachable
    rays; ``converged`` is therefore defined as
    ``num_converged == num_rays`` and the exact counts are retained.

    Attributes:
        field_reports: One :class:`RobustFieldReport` per processed field
            group, from the axis outward.
        num_rays: Total number of requested rays.
        num_converged: Number of rays that met the solver tolerance.
        converged: ``num_converged == num_rays``.
        seed_residual: Worst (max) seed residual across the field polishes.
        final_residual: Worst (max) final residual across the field
            polishes.
        final_polish_iterations: Largest Newton iteration count among the
            field polishes.
        fallback_used: Whether any field used a substitute strategy (see
            :attr:`RobustFieldReport.fallback_used`).
        num_unreachable: Number of rays that cannot reach their target.
        num_not_converged: Number of rays on which the solver gave up.
        num_refolded: Number of solved rays that first hit their target from
            behind a fold of the pupil.
        map_order: Highest order of the pupil maps.
    """

    field_reports: tuple
    num_rays: int
    num_converged: int
    converged: bool
    seed_residual: float
    final_residual: float
    final_polish_iterations: int
    fallback_used: bool
    num_unreachable: int = 0
    num_not_converged: int = 0
    num_refolded: int = 0
    map_order: int = 0

    def __str__(self) -> str:
        """A short text about the call."""
        fields = len(self.field_reports)
        return (
            f"Robust ray aiming: {self.num_converged} of {self.num_rays} rays "
            f"solved over {fields} field group{'' if fields == 1 else 's'}, "
            f"{self.num_unreachable} unreachable, "
            f"{self.num_not_converged} not converged, "
            f"{self.num_refolded} refolded, map order {self.map_order}, "
            f"worst residual {self.final_residual:.2g} mm."
        )


@register_aimer("robust")
class RobustRayAimer(BaseRayAimer):
    """Real ray aiming for all systems, including wide-angle and fast ones.

    All fields and wavelengths of a call are solved together. The pupil maps are
    kept for later calls, but they are only starting values: a ray is returned
    only if its own trace hits the target. A ray that cannot reach its target
    (vignetting, total reflection, a fold of the pupil) is NaN and does not
    affect the others.

    Attributes:
        optic (Optic): The optical system instance.
        max_iter (int): Maximum number of iterations for the internal solver.
        tol (float): Largest miss of a solved ray at the stop in mm. The value
            1e-6, which is also the default of ``set_aiming``, limits the miss
            to 1e-7 of the stop radius as well.
        scale_fields (bool): Retained for constructor-signature stability. It
            has no effect.
    """

    def __init__(
        self,
        optic: Optic,
        max_iter: int = 20,
        tol: float = 1e-8,
        scale_fields: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialize the RobustRayAimer.

        Args:
            optic (Optic): The optical system to aim rays for.
            max_iter (int, optional): Maximum number of iterations. Defaults to 20.
            tol (float, optional): Error tolerance for convergence. Defaults to 1e-8.
            scale_fields (bool, optional): No-op, retained for backward
                compatibility. Defaults to True.
            **kwargs: Additional keyword arguments passed to BaseRayAimer.
        """
        super().__init__(optic, **kwargs)
        self.scale_fields = scale_fields
        self.max_iter = max_iter
        self.tol = tol
        # For the guess of a caller. The engine needs none.
        self._iterative = IterativeRayAimer(optic, max_iter=max_iter, tol=tol)
        self._engine = AimingEngine(optic, max_iter=max_iter, tol=tol)
        #: Aggregate report of the most recent :meth:`aim_rays` call. Set
        #: before raising on a total field failure, so the failure can be
        #: inspected.
        self.last_report: RobustSolveReport | None = None

    def aim_rays(
        self,
        fields: tuple,
        wavelengths: Any,
        pupil_coords: tuple,
        initial_guess: tuple | None = None,
    ) -> tuple:
        """Calculate ray starting coordinates.

        Args:
            fields (tuple): Field coordinates ``(Hx, Hy)``.
            wavelengths (Any): Wavelengths in microns.
            pupil_coords (tuple): Normalized pupil coordinates ``(Px, Py)``.
            initial_guess (tuple | None, optional): Optional starting guess.
                If provided, the method first attempts to solve directly
                using the iterative solver with this guess; only on failure
                does it solve the rays without it.

        Returns:
            tuple: Solved ray parameters ``(x, y, z, L, M, N)``. NaN for a ray that
            cannot reach its target.

        Raises:
            ValueError: If every ray for a field fails to converge (a
                misconfiguration, not ordinary partial vignetting).
        """
        if initial_guess is not None:
            try:
                result = self._iterative.aim_rays(
                    fields, wavelengths, pupil_coords, initial_guess=initial_guess
                )
            except ValueError:
                pass  # Solve without the guess. The report calls this a fallback.
            else:
                self.last_report = self._report_for_initial_guess(fields, wavelengths)
                return result

        aimed = self._engine.aim(fields, wavelengths, pupil_coords)
        self.last_report = _report(aimed, guess_failed=initial_guess is not None)
        for field in self.last_report.field_reports:
            if field.final_polish.num_converged == 0:
                raise ValueError(_failure_message(field))
        if not self.last_report.converged:
            warn_lost_rays(self.optic, _losses(self.last_report))
        return aimed.launch

    def _report_for_initial_guess(
        self, fields: tuple, wavelengths: Any
    ) -> RobustSolveReport:
        """Aggregate report for a call solved directly from a caller guess."""
        polish = self._iterative.last_report
        if polish is None:  # pragma: no cover - aim_rays always sets it
            polish = SolveReport(
                seed_residual=float("nan"),
                final_residual=float("nan"),
                converged=True,
                iterations=0,
                num_rays=0,
                num_converged=0,
            )
        Hx, Hy = fields
        hx0 = float(be.to_numpy(be.as_array_1d(Hx)).reshape(-1)[0])
        hy0 = float(be.to_numpy(be.as_array_1d(Hy)).reshape(-1)[0])
        if hasattr(wavelengths, "__len__"):
            wl0 = float(be.to_numpy(be.as_array_1d(wavelengths)).reshape(-1)[0])
        else:
            wl0 = float(wavelengths)
        field_report = RobustFieldReport(
            Hx=hx0,
            Hy=hy0,
            wavelength=wl0,
            final_polish=polish,
            chief_seed_strategy="initial_guess",
            used_cached_map=False,
            edge_probe_fallbacks=0,
            calibration_used=False,
            fallback_used=polish.fallback_used,
        )
        return RobustSolveReport(
            field_reports=(field_report,),
            num_rays=polish.num_rays,
            num_converged=polish.num_converged,
            converged=polish.num_converged == polish.num_rays,
            seed_residual=polish.seed_residual,
            final_residual=polish.final_residual,
            final_polish_iterations=polish.iterations,
            fallback_used=polish.fallback_used,
        )


def _losses(report: RobustSolveReport) -> list[tuple]:
    """The ray counts of each field, over all wavelengths."""
    counts: dict[tuple[float, float], list[int]] = {}
    for field in report.field_reports:
        entry = counts.setdefault((field.Hx, field.Hy), [0, 0, 0])
        entry[0] += field.final_polish.num_rays
        entry[1] += field.num_unreachable
        entry[2] += field.num_not_converged
    return [(*field, *entry) for field, entry in counts.items()]


def _failure_message(field: RobustFieldReport) -> str:
    """Error message for a field without any solved ray."""
    where = f"(Hx={field.Hx}, Hy={field.Hy})"
    if field.chief_seed_strategy == "failed":
        return (
            f"RobustRayAimer: chief ray failed to converge for field {where} "
            "after marching from the axis and scanning around the paraxial seed; "
            "check the system configuration."
        )
    return (
        f"RobustRayAimer: every ray failed to converge for field {where}; "
        "check the system configuration."
    )


def _report(aimed: AimedRays, guess_failed: bool) -> RobustSolveReport:
    """The report of a call of the engine.

    Args:
        aimed: The result of the engine.
        guess_failed: Whether a guess of the caller was tried and failed.
    """
    solved = aimed.status == RayStatus.SOLVED
    by_group = np.argsort(aimed.group, kind="stable")
    ends = np.cumsum(np.bincount(aimed.group, minlength=len(aimed.field)))
    rays_of = np.split(by_group, ends[:-1])
    reports = []
    for group in np.argsort((aimed.field[:, :2] ** 2).sum(axis=1), kind="stable"):
        rays = rays_of[group]
        num_solved = int(solved[rays].sum())
        polish = SolveReport(
            seed_residual=_worst(aimed.start_miss[rays]),
            final_residual=_worst(aimed.miss[rays]),
            converged=num_solved == len(rays),
            iterations=int(aimed.steps[rays].max()),
            num_rays=len(rays),
            num_converged=num_solved,
            fallback_used=bool(aimed.lost_at_first[rays].any()),
            converged_mask=solved[rays],
        )
        strategy = str(aimed.chief_strategy[group])
        edges_lost = int(aimed.edge_probe_fallbacks[group])
        Hx, Hy, wavelength = aimed.field[group].tolist()
        reports.append(
            RobustFieldReport(
                Hx=Hx,
                Hy=Hy,
                wavelength=wavelength,
                final_polish=polish,
                chief_seed_strategy=strategy,
                used_cached_map=strategy == "cached_map",
                edge_probe_fallbacks=edges_lost,
                calibration_used=strategy != "cached_map",
                num_unreachable=int(
                    (aimed.status[rays] == RayStatus.UNREACHABLE).sum()
                ),
                num_not_converged=int(
                    (aimed.status[rays] == RayStatus.NOT_CONVERGED).sum()
                ),
                num_refolded=int(aimed.refolded[rays].sum()),
                map_order=int(aimed.map_order[group]),
                fallback_used=guess_failed
                or strategy in ("marching", "scan", "failed")
                or edges_lost > 0
                or polish.fallback_used,
            )
        )
    polishes = [report.final_polish for report in reports]
    return RobustSolveReport(
        field_reports=tuple(reports),
        num_rays=len(solved),
        num_converged=int(solved.sum()),
        converged=bool(solved.all()),
        seed_residual=max(p.seed_residual for p in polishes),
        final_residual=max(p.final_residual for p in polishes),
        final_polish_iterations=max(p.iterations for p in polishes),
        fallback_used=any(report.fallback_used for report in reports),
        num_unreachable=sum(report.num_unreachable for report in reports),
        num_not_converged=sum(report.num_not_converged for report in reports),
        num_refolded=sum(report.num_refolded for report in reports),
        map_order=max(report.map_order for report in reports),
    )


def _worst(miss: np.ndarray) -> float:
    """The largest miss of the rays that arrive, infinite if none does."""
    arrived = miss[np.isfinite(miss)]
    return float(arrived.max()) if len(arrived) else float("inf")
