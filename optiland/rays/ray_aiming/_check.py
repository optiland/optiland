"""A check that shows whether paraxial ray aiming is good enough for a lens.

The chief ray and four edge rays of each field are aimed paraxially and traced
to the stop in one batch. Where they land is compared with where the pupil asks
them to be.

Kramer Harrison, 2026
"""

from __future__ import annotations

import logging
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import optiland.backend as be
from optiland import _epoch
from optiland.backend._torch import loaded_torch
from optiland.paraxial_path import shared_path_scope
from optiland.rays.ray_aiming._aiming_call import AimingStop
from optiland.rays.ray_aiming._stop_solver import StopSolver
from optiland.rays.ray_aiming._warnings import (
    RayAimingWarning,
    aiming_mode,
    aiming_warnings_silenced,
    field_text,
    is_new_state,
)
from optiland.rays.ray_aiming.initialization import _quiet_stop_radius
from optiland.rays.ray_aiming.paraxial import ParaxialRayAimer

if TYPE_CHECKING:
    from optiland.optic import Optic

logger = logging.getLogger(__name__)

# Largest miss of a good lens, as a fraction of the stop radius.
PARAXIAL_MISS_LIMIT = 0.2

# The chief ray and four edge rays, in normalized pupil coordinates.
_PX = (0.0, 1.0, -1.0, 0.0, 0.0)
_PY = (0.0, 0.0, 0.0, 1.0, -1.0)

# The state of each lens at its last check.
_CHECKED: WeakKeyDictionary[Optic, str] = WeakKeyDictionary()


@dataclass(frozen=True)
class ParaxialCheck:
    """How well paraxial aiming fills the stop of one lens.

    Attributes:
        miss: Worst miss over all fields, as a fraction of the stop radius.
            Infinite if no check ray arrived.
        lost: Number of check rays that did not arrive at the stop.
        field: Normalized coordinates of the worst field. It is the field of
            the worst miss, or the field with the most lost rays if rays were
            lost and the miss is within the limit.
        field_index: Index of the worst field in ``optic.fields``.
    """

    miss: float
    lost: int
    field: tuple[float, float]
    field_index: int

    @property
    def is_good(self) -> bool:
        """Whether no ray was lost and the miss is within the limit."""
        return self.lost == 0 and self.miss <= PARAXIAL_MISS_LIMIT


def check_paraxial_aiming(optic: Optic) -> ParaxialCheck | None:
    """Check paraxial ray aiming at the primary wavelength.

    Paraxial aiming is used whatever mode the lens is set to. The lens is not
    changed.

    Args:
        optic: The optical system.

    Returns:
        The result, or None if the check cannot be evaluated.
    """
    try:
        on_torch = be.get_backend() == "torch"
        with (
            loaded_torch().no_grad() if on_torch else nullcontext(),
            _quiet_stop_radius(),
        ):
            return _check(optic)
    except Exception:
        logger.debug("The paraxial aiming check failed", exc_info=True)
        return None


def warn_if_paraxial_aiming_fails(optic: Optic) -> None:
    """Warn if a lens aimed paraxially does not fill its stop as asked.

    Silent for the real aiming modes, inside an evaluation epoch, an
    optimization or a tolerancing run, and if the lens was checked before in
    its present state.

    Args:
        optic: The optical system.
    """
    if aiming_warnings_silenced() or _epoch.current() is not None:
        return
    if aiming_mode(optic) != "paraxial" or not is_new_state(_CHECKED, optic):
        return

    check = check_paraxial_aiming(optic)
    if check is None or check.is_good:
        return

    where = field_text(*check.field)
    if PARAXIAL_MISS_LIMIT < check.miss < float("inf"):
        problem = f"misses the stop by {check.miss:.0%} of its radius at field {where}"
    else:
        rays = "1 check ray" if check.lost == 1 else f"{check.lost} check rays"
        problem = f"loses {rays} before the stop, worst at field {where}"
    warnings.warn(
        f"Paraxial ray aiming {problem}. Results for this lens may be wrong. "
        'Turn on real ray aiming: optic.ray_tracer.set_aiming("robust").',
        RayAimingWarning,
        stacklevel=3,
    )


def _check(optic: Optic) -> ParaxialCheck:
    """Body of :func:`check_paraxial_aiming`, which may raise."""
    # One entry per distinct field, with the index of its first appearance.
    fields: dict[tuple[float, float], int] = {}
    for index, (hx, hy) in enumerate(optic.fields.get_field_coords()):
        fields.setdefault((float(hx), float(hy)), index)
    coords = list(fields)

    n = len(_PX)
    Hx = be.array([hx for hx, _ in coords for _ in _PX])
    Hy = be.array([hy for _, hy in coords for _ in _PX])
    Px = be.array(list(_PX) * len(coords))
    Py = be.array(list(_PY) * len(coords))
    Px, Py = optic.fields.apply_vignetting(Hx, Hy, Px, Py)

    wavelength = optic.primary_wavelength
    stop = AimingStop.for_optic(optic)
    radius = float(be.to_numpy(stop.radius))
    if not 0.0 < radius < float("inf"):
        raise ValueError(f"No usable stop radius: {radius}")

    with shared_path_scope(optic.surfaces):
        launch = ParaxialRayAimer(optic).aim_rays((Hx, Hy), wavelength, (Px, Py))
        launch = be.to_numpy(be.stack([v * be.ones_like(Px) for v in launch]))
        solver = StopSolver(optic, stop, max_iter=1, tol=1.0)
        x, y = solver.stop_point(launch, be.to_numpy(be.full_like(Px, wavelength)))

    Px, Py = be.to_numpy(Px), be.to_numpy(Py)
    # NaN marks a ray that did not arrive.
    misses = [
        float(((x[i] - radius * Px[i]) ** 2 + (y[i] - radius * Py[i]) ** 2) ** 0.5)
        / radius
        for i in range(len(Px))
    ]
    per_field = [misses[i * n : (i + 1) * n] for i in range(len(coords))]
    lost = [sum(m != m for m in group) for group in per_field]
    worst = [max((m for m in group if m == m), default=-1.0) for group in per_field]

    miss = max(worst)
    at = worst.index(miss)
    if miss < 0.0:
        miss = float("inf")
    if any(lost) and (miss <= PARAXIAL_MISS_LIMIT or miss == float("inf")):
        at = lost.index(max(lost))
    return ParaxialCheck(miss, sum(lost), coords[at], fields[coords[at]])
