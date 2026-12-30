"""Wide search for a chief ray, the last resort of ray aiming.

It is for fields whose chief ray is found neither from the paraxial ray nor by
following it from the axis.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.rays.ray_aiming._stop_solver import _to_backend, _to_numpy
from optiland.rays.ray_aiming.pupil_map import to_float

if TYPE_CHECKING:
    from optiland.rays.ray_aiming._stop_solver import StopSolver

_NUM_CANDIDATES = 2001


def _scan_candidate_offsets(
    g_xi: float, g_eta: float, Hx: float, Hy: float, n: int
) -> tuple:
    """Transverse ``(xi, eta)`` offsets of the chief-scan candidates.

    The offsets parameterize a line *through the fresh paraxial seed*: the
    candidate at index ``n // 2`` is exactly ``(0, 0)`` (the seed itself),
    and every other candidate displaces the seed within the entry frame's
    transverse plane only. The sweep direction comes from the local field
    coordinates ``(Hx, Hy)`` normalized -- the meridional ``eta`` axis for
    a zero/degenerate field -- and the sweep half-width scales with the
    seed's own transverse offset from the first-surface anchor
    (``g_xi, g_eta``), which is invariant under a rigid translation of the
    system.

    Args:
        g_xi, g_eta: Transverse components of (seed - first-surface vertex)
            in the entry frame.
        Hx, Hy: Normalized field coordinates of the chief solve.
        n: Number of candidates (odd keeps the exact seed in the sweep).

    Returns:
        tuple: ``(xi_offsets, eta_offsets)`` backend arrays of length ``n``.
    """
    h_norm = (Hx * Hx + Hy * Hy) ** 0.5
    if h_norm < 1e-12:
        dir_xi, dir_eta = 0.0, 1.0
    else:
        dir_xi, dir_eta = Hx / h_norm, Hy / h_norm

    seed_offset = (g_xi * g_xi + g_eta * g_eta) ** 0.5
    scale = max(50.0, 20.0 * seed_offset)

    r = be.linspace(-scale, scale, n)
    # Force the center candidate to exactly zero so it reproduces the seed
    # bit-for-bit (linspace's midpoint is only zero to round-off).
    center = be.arange_indices(n) == n // 2
    r = be.where(center, be.zeros_like(r), r)
    return dir_xi * r, dir_eta * r


def scan_chief(
    solver: StopSolver, seed: np.ndarray, wavelength: float, field: np.ndarray
) -> np.ndarray | None:
    """Search a wide line of launches through the paraxial chief ray.

    For an object at infinity, the candidates are parallel rays that are displaced
    across the entry direction. For a finite object, they fan out from the object
    point and cross the plane through the vertex of the first surface at points
    displaced in the same way. So both sweep the same width across the front of the
    system, and a rigid shift of the system changes nothing.

    Args:
        solver: Solver for the present state of the system.
        seed: Paraxial chief ray ``(x, y, z, L, M, N)`` of the field.
        wavelength: Wavelength in microns.
        field: Normalized field coordinates ``(Hx, Hy)``.

    Returns:
        np.ndarray | None: The launch, shape ``(6, 1)``, that hits the stop centre and
        started nearest to the paraxial ray, if there is one.
    """
    stop, n = solver.stop, _NUM_CANDIDATES
    path = solver.optic.surfaces.build_paraxial_path()
    vertex = np.array([to_float(c) for c in path.vertices_gcs[1]])
    across = np.array([stop.param.u, stop.param.v])
    origin, direction = seed[:3], seed[3:]
    crossing = origin
    if not stop.is_inf:
        entry = np.array([to_float(c) for c in path.entry_direction])
        along, reach = direction @ entry, (vertex - origin) @ entry
        if along <= 1e-12 or reach <= 0.0:
            return None  # The paraxial ray never gets to the first surface.
        crossing = origin + reach / along * direction
    offset = _to_numpy(
        _scan_candidate_offsets(*(across @ (crossing - vertex)), *field, n)
    )
    launch = np.repeat(seed[:, None], n, axis=1)
    if stop.is_inf:
        bound = stop.param.bind(*_to_backend(launch))
        launch = _to_numpy(bound.launch(*_to_backend(offset)))
    else:
        aim = (crossing - origin)[:, None] + across.T @ offset
        center = n // 2
        launch[3:] = aim / np.linalg.norm(aim, axis=0)
        launch[3:, center] = direction

    # The solver cannot move a candidate that does not reach the stop, but would trace
    # it in each iteration. At wide fields these are most of them.
    wavelengths = np.full(n, wavelength)
    alive = np.isfinite(solver.stop_miss(launch, wavelengths))
    if not alive.any():
        return None
    found, converged = solver.solve(launch[:, alive], wavelengths[alive])
    if not converged.any():
        return None
    # A wide sweep can also find remote solutions, so the nearest start counts.
    distance = np.where(converged, np.hypot(*offset[:, alive]), np.inf)
    return found[:, [distance.argmin()]]
