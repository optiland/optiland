"""What one ray aiming solve works on, and how far it has come.

:class:`StopTarget` is the problem: which rays must hit which points of the
stop. It does not change during a solve. :class:`SolveState` is the progress of
the solve. It holds the arithmetic that needs no traced ray, and
``IterativeRayAimer`` runs the phases that trace.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be

if TYPE_CHECKING:
    from optiland.rays.ray_aiming.parameterization import LaunchParameterization


def max_abs_residual(ex: Any, ey: Any) -> float:
    """Max-abs stop residual over rays, ignoring NaN (inf if all NaN)."""
    values = np.concatenate(
        [np.abs(be.to_numpy(ex)).reshape(-1), np.abs(be.to_numpy(ey)).reshape(-1)]
    )
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else float("inf")


@dataclass(frozen=True)
class StopTarget:
    """The problem of one solve: rays, and the stop points they must hit.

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
