"""Chief Ray Aiming for Field Solves

A field that is defined by its image height is solved with trial chief rays. This
module aims those rays with the ray aiming mode of the system, so that the field
solve and the ray trace use the same chief ray.

Ray aimers read their seed rays from the field definition. While a trial chief ray
is aimed, the field definition must take the field coordinates it is given as the
trial field parameters: solving for them again would never end. The flag read by
:func:`is_aiming_trial_chief` tells it so.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland import _epoch
from optiland.utils import machine_eps

try:
    import torch
except (ImportError, ModuleNotFoundError):
    torch = None

if TYPE_CHECKING:
    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.rays.ray_aiming.base import BaseRayAimer

# Trial chief rays are aimed to this fraction of the configured tolerance, so that the
# aiming error stays below the tolerance of the field solve.
_AIMING_TOL_FACTOR = 1e-3

_aiming_trial_chief: ContextVar[bool] = ContextVar(
    "optiland_aiming_trial_chief", default=False
)


def is_aiming_trial_chief() -> bool:
    """Whether a ray aimer is aiming a trial chief ray in this context."""
    return _aiming_trial_chief.get()


def uses_ray_aiming(optic: Optic) -> bool:
    """Whether the system aims its rays with anything but the paraxial aimer."""
    tracer = getattr(optic, "ray_tracer", None)
    config = getattr(tracer, "ray_aiming_config", None)
    return config is not None and config["mode"] != "paraxial"


def chief_ray_tolerance(optic: Optic) -> float:
    """Tolerance to which the chief ray is known: 0 for paraxial aiming."""
    if not uses_ray_aiming(optic):
        return 0.0
    return optic.ray_tracer.ray_aiming_config["tol"]


def _create_chief_aimer(optic: Optic) -> BaseRayAimer:
    """Create an aimer of the configured mode for trial chief rays.

    It is separate from the ray generator's own aimer, which may be running when
    a field is solved and whose stored solutions belong to normalized fields.
    """
    config = dict(optic.ray_tracer.ray_aiming_config)
    # Each trial has new field parameters, so a result cache would never be hit.
    config.pop("cache", None)
    tol = config["tol"]
    reachable = machine_eps(be.array([0.0])) ** 0.75
    config["tol"] = min(tol, max(tol * _AIMING_TOL_FACTOR, reachable))

    generator = type(optic.ray_tracer.ray_generator)(optic)
    generator.set_ray_aiming(**config)
    return generator.aimer


def _chief_aimer(optic: Optic) -> BaseRayAimer:
    """The aimer for trial chief rays, one per evaluation epoch.

    Sharing it lets the robust aimer start from the solutions of earlier trials.
    """
    epoch = _epoch.current()
    if epoch is None:
        return _create_chief_aimer(optic)
    key = ("chief_aimer", _epoch.numeric_context())
    return epoch.get_or_compute(optic, key, lambda: _create_chief_aimer(optic))


def aim_chief_rays(
    optic: Optic, field_x: BEArray, field_y: BEArray, seed: tuple
) -> tuple:
    """Aim trial chief rays with the ray aiming mode of the system.

    Args:
        optic: The optical system.
        field_x: The x field parameters of the trial.
        field_y: The y field parameters of the trial.
        seed: Launch state ``(x, y, z, L, M, N)`` of the chief rays aimed at the
            paraxial entrance pupil.

    Returns:
        tuple: The aimed launch state ``(x, y, z, L, M, N)``.

    Raises:
        ValueError: If the aimer finds no chief ray.
    """
    aimer = _chief_aimer(optic)
    zeros = be.zeros_like(field_x)

    def aim(guess: tuple) -> tuple:
        return aimer.aim_rays(
            (field_x, field_y),
            optic.primary_wavelength,
            (zeros, zeros),
            initial_guess=guess,
        )

    token = _aiming_trial_chief.set(True)
    try:
        if be.get_backend() != "torch" or not torch.is_grad_enabled():
            return aim(seed)
        # A fallback of the aimer may drop the graph of the field parameters. So
        # solve without a graph, then aim once more from the solution, with the
        # components that hold the field taken from the seed.
        with torch.no_grad():
            solved = aim(seed)
        if optic.object_surface.is_infinite:
            return aim((*solved[:3], *seed[3:]))
        return aim((*seed[:3], *solved[3:]))
    finally:
        _aiming_trial_chief.reset(token)
