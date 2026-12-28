"""The warnings of ray aiming, and where they are silent.

A lens gets each warning once per state. Optimizers and tolerancing runs change
the lens in every step, so they run in a silent scope.

Kramer Harrison, 2026
"""

from __future__ import annotations

import functools
import logging
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar
from weakref import WeakKeyDictionary

import optiland.backend as be
from optiland import _epoch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from optiland.optic import Optic

F = TypeVar("F", bound="Callable[..., Any]")

logger = logging.getLogger(__name__)


class RayAimingWarning(UserWarning):
    """Ray aiming is not good enough for a lens, or it loses rays."""


_SILENT: ContextVar[bool] = ContextVar("optiland_silent_aiming", default=False)

# The state of each lens at its last warning about lost rays.
_LOST: WeakKeyDictionary[Optic, str] = WeakKeyDictionary()


def aiming_warnings_silenced() -> bool:
    """Whether an optimization or a tolerancing run is in progress."""
    return _SILENT.get()


@contextmanager
def silence_aiming_warnings() -> Iterator[None]:
    """Run a block without ray aiming warnings.

    A lens that would be warned about in the block still gets its warning
    after it.
    """
    token = _SILENT.set(True)
    try:
        yield
    finally:
        _SILENT.reset(token)


def silent_aiming(function: F) -> F:
    """Run a function without ray aiming warnings."""

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with silence_aiming_warnings():
            return function(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


def optimization_run(function: F) -> F:
    """Silence a run of an optimizer, then check the lenses it leaves behind.

    The first argument of ``function`` is an optimization problem, or has one
    as ``problem``. A run inside another silent scope is not checked.
    """

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nested = _SILENT.get()
        with silence_aiming_warnings():
            result = function(*args, **kwargs)
        if not nested:
            first = args[0] if args else kwargs.get("problem")
            problem = getattr(first, "problem", first)
            # A variable of a user need not refer to a lens.
            variables = getattr(problem, "variables", ())
            for optic in {getattr(v, "optic", None) for v in variables}:
                _warn_if_robust_aiming_loses_rays(optic)
        return result

    return wrapper  # type: ignore[return-value]


def aiming_mode(optic: Any) -> str | None:
    """The ray aiming mode of a lens, or None if it has no setting."""
    tracer = getattr(optic, "ray_tracer", None)
    config = getattr(tracer, "ray_aiming_config", None)
    return None if config is None else config.get("mode")


def is_new_state(seen: WeakKeyDictionary[Optic, str], optic: Optic) -> bool:
    """Whether the lens changed since the last call for it, and record it."""
    try:
        state = _epoch.fingerprint(optic)
        if seen.get(optic) == state:
            return False
        seen[optic] = state
    except Exception:
        logger.debug("The state of the lens cannot be read", exc_info=True)
        return False
    return True


def warn_lost_rays(
    optic: Optic, fields: list[tuple[float, float, int, int, int]]
) -> None:
    """Warn that real ray aiming lost rays.

    Args:
        optic: The optical system.
        fields: ``(Hx, Hy, num_rays, num_unreachable, num_not_converged)`` of
            each field.
    """
    unreachable = sum(field[3] for field in fields)
    stalled = sum(field[4] for field in fields)
    if not (unreachable or stalled) or _SILENT.get():
        return
    if not is_new_state(_LOST, optic):
        return

    worst = max(fields, key=lambda field: field[3] + field[4])
    total = sum(field[2] for field in fields)
    where = field_text(*worst[:2])
    lost = unreachable or stalled
    reason = (
        "cannot reach the stop (blocked by total internal reflection or a "
        "missed surface)"
        if unreachable
        else "did not converge"
    )
    if len(fields) == 1 or worst[3] + worst[4] == unreachable + stalled:
        message = f"{lost} of {worst[2]} rays at field {where} {reason}"
    else:
        lost_there = worst[3] + worst[4]
        message = (
            f"{lost} of {total} rays {reason}, the worst field is {where} with "
            f"{lost_there} of {worst[2]} rays lost"
        )
    if unreachable and stalled:
        message += f", and {stalled} did not converge"
    message += ". They are treated as vignetted."
    if stalled:
        message += " Please report this lens."
    warnings.warn(f"Ray aiming: {message}", RayAimingWarning, stacklevel=3)


def _warn_if_robust_aiming_loses_rays(optic: Optic) -> None:
    """Aim the chief and edge rays of all fields of a lens with robust aiming.

    The aimer warns about the rays that it loses.
    """
    if aiming_mode(optic) != "robust":
        return

    try:
        px, py = [0.0, 1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, -1.0]
        coords = list(dict.fromkeys(optic.fields.get_field_coords()))
        optic.ray_tracer.ray_generator.generate_rays(
            be.array([hx for hx, _ in coords for _ in px]),
            be.array([hy for _, hy in coords for _ in py]),
            be.array(px * len(coords)),
            be.array(py * len(coords)),
            optic.primary_wavelength,
        )
    except Warning:
        raise  # a warning that a filter turned into an error
    except Exception:
        logger.debug("The lens cannot be checked for lost rays", exc_info=True)


def field_text(hx: float, hy: float) -> str:
    """Normalized field coordinates as text."""
    return f"({float(hx):.3g}, {float(hy):.3g})"
