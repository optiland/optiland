"""Warns about surface shapes that third-order aberrations leave out.

The third-order theory describes a surface by its paraxial curvature and conic
constant, plus the r^4 term of an even or odd asphere. Any other shape is
ignored.
"""

from __future__ import annotations

import inspect
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import numpy as np

import optiland.backend as be
from optiland.geometries.even_asphere import EvenAsphere
from optiland.geometries.odd_asphere import OddAsphere
from optiland.geometries.plane import Plane
from optiland.geometries.standard import StandardGeometry
from optiland.rays.ray_aiming._warnings import aiming_warnings_silenced, is_new_state

if TYPE_CHECKING:
    from optiland._types import BEArray
    from optiland.optic.context import OpticDataContext

logger = logging.getLogger(__name__)

# The state of each lens at its last check.
_CHECKED: WeakKeyDictionary[Any, str] = WeakKeyDictionary()

# Smaller rings show a low-order term that a larger high-order term hides at the
# beam height. They also serve a surface whose sag is not defined that far out.
_RING_SCALES = (1.0, 0.25, 0.0625)


def is_even_asphere(geometry: Any) -> bool:
    """Whether a geometry is an even asphere without odd terms.

    True only for an even asphere, so ``_may_leave_out_terms`` can skip the sag
    check: third-order theory reads its r^4 term. An odd asphere subclasses it
    but is not one, because it can also carry r^1, r^3 and higher odd terms.

    Args:
        geometry: A surface geometry.

    Returns:
        True for an even asphere. An odd asphere subclasses it but is not one.
    """
    return isinstance(geometry, EvenAsphere) and not isinstance(geometry, OddAsphere)


def _quartic_coefficient(geometry: Any) -> float:
    """The r^4 coefficient of an even or odd asphere's sag beyond that of the conic.

    The excess is the r^4 term A4 of the base conic of the same constant K at its
    paraxial curvature (0 for other geometries). An r^2 term A2 moves the
    paraxial curvature from c to c' = c + 2 A2, so besides A4 the base conic
    gives (1 + K) (c^3 - c'^3) / 8.

    Args:
        geometry: A surface geometry.

    Returns:
        The effective r^4 coefficient beyond the base conic.
    """
    if not isinstance(geometry, EvenAsphere):
        return 0.0
    coefficients = geometry.coefficients
    index = 3 if isinstance(geometry, OddAsphere) else 1
    quartic = coefficients[index] if len(coefficients) > index else 0.0
    base_curvature = 1 / geometry.radius
    paraxial_curvature = 1 / geometry.paraxial_radius
    return quartic + (1 + geometry.k) * (base_curvature**3 - paraxial_curvature**3) / 8


def is_ideal_lens(surface: Any) -> bool:
    """Whether a surface is an ideal (``paraxial``) lens.

    Args:
        surface: A surface.

    Returns:
        True for a thin-lens interaction.
    """
    model = surface.interaction_model
    return getattr(model, "interaction_type", None) == "thin_lens"


def _may_leave_out_terms(surface: Any) -> bool:
    """Whether the sag of a surface has to be compared with its conic."""
    geometry = surface.geometry
    return not (
        type(geometry) in (StandardGeometry, Plane)
        or is_even_asphere(geometry)
        or is_ideal_lens(surface)
    )


def _ring(geometry: Any, radius: float) -> tuple[float, float]:
    """Compare the sag with the sag that the theory uses, on one ring.

    Returns:
        The largest difference and the rounding level of the sag.
    """
    # The offset keeps the points off the axes and diagonals.
    azimuths = np.linspace(0, 2 * np.pi, 16, endpoint=False) + 0.3
    x, y = radius * np.cos(azimuths), radius * np.sin(azimuths)
    sag = np.asarray(be.to_numpy(geometry.sag(be.array(x), be.array(y))))
    vertex = float(be.to_numpy(getattr(geometry, "paraxial_radius", geometry.radius)))
    curvature = 0.0 if np.isinf(vertex) else 1 / vertex
    conic = float(be.to_numpy(getattr(geometry, "k", 0.0)))
    with np.errstate(invalid="ignore"):
        root = np.sqrt(1 - (1 + conic) * curvature**2 * radius**2)
    expected = curvature * radius**2 / (1 + root)
    quartic = float(be.to_numpy(_quartic_coefficient(geometry)))
    expected = expected + quartic * radius**4
    eps = np.finfo(np.asarray(be.to_numpy(be.array(1.0))).dtype).eps
    # The floor of 1e-10 mm covers sags that are solved for iteratively.
    rounding = 20 * eps * max(float(np.max(np.abs(sag))), abs(float(expected)))
    return float(np.max(np.abs(sag - expected))), float(rounding) + 1e-10


def _leaves_out_terms(geometry: Any, height: float) -> bool:
    """Whether the shape differs from the theory in fourth order or lower.

    A difference of order r^n is 2^n times larger on the ring of twice the
    radius. Terms above fourth order do not enter third-order aberrations, so an
    order clearly above 4 is not reported.
    """
    for scale in _RING_SCALES:
        try:
            outer, rounding = _ring(geometry, height * scale)
            inner, _ = _ring(geometry, height * scale / 2)
        except ValueError:  # outside the normalization of the surface
            continue
        # A NaN, outside the domain of the sag, fails both comparisons.
        if outer > rounding and inner > rounding and np.log2(outer / inner) <= 5:
            return True
    return False


def _caller_stacklevel() -> int:
    """The stacklevel of the first frame outside this package.

    The public calls reach the warning at different depths.
    """
    package = str(Path(__file__).parent)
    frame, level = inspect.currentframe().f_back, 1
    while frame is not None and frame.f_code.co_filename.startswith(package):
        frame, level = frame.f_back, level + 1
    return level


def warn_ignored_terms(optic: OpticDataContext, ya: BEArray, yb: BEArray) -> None:
    """Warn if third-order aberrations leave out a part of a surface's shape.

    Each state of a lens is checked once. Silent in an optimization or a
    tolerancing run.

    Args:
        optic: The optical system.
        ya: Marginal ray height at each surface.
        yb: Chief ray height at each surface.
    """
    if aiming_warnings_silenced():
        return
    candidates = [
        (index, surface)
        for index, surface in enumerate(optic.surfaces)
        if 0 < index < optic.surfaces.num_surfaces - 1 and _may_leave_out_terms(surface)
    ]
    if not candidates or not is_new_state(_CHECKED, optic):
        return

    names = []
    for index, surface in candidates:
        try:
            height = sum(abs(float(be.to_numpy(y[index]).item())) for y in (ya, yb))
            if not (np.isfinite(height) and height > 0):
                height = 1.0
            if _leaves_out_terms(surface.geometry, height):
                names.append(f"surface {index} ({surface.geometry})")
        except Warning:
            raise  # a warning that a filter turned into an error
        except Exception:
            logger.debug("Surface %d cannot be checked", index, exc_info=True)

    if names:
        warnings.warn(
            "Third-order (Seidel) aberrations use only the base conic of "
            f"{', '.join(names)}. They leave out the rest of the shape, so the "
            "results may be wrong.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )
