"""Compensated glass substitution on a deep copy of an optic.

Pure functions, no Qt. They implement section 9.2 of the Materials spec:

* ``POWER_REFOCUS`` keeps each swapped element's thin-lens power at the primary
  wavelength by re-solving its curvatures, then refocuses the image distance.
* ``RAW`` only replaces the material.

The element power uses the neighbouring media, so it is exact for thin
elements in air and generalises to cemented elements:
``phi = (n_e - n_pre) c1 + (n_post - n_e) c2``.
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be

from .materials_model import (
    SUBSTITUTABLE_KINDS,
    Compensation,
    GlassRef,
    RowFlag,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from optiland.optic import Optic

logger = logging.getLogger(__name__)

_EPS = 1e-12


@dataclass(frozen=True)
class Element:
    """One glass element: the surface that enters the glass and the one that leaves.

    Attributes:
        first: Index of the surface whose ``material_post`` is the glass.
        second: Index of the surface that follows (``first + 1``).
        cemented_first: True when ``first`` is shared with the previous glass element.
        cemented_second: True when ``second`` is shared with the next glass element.
    """

    first: int
    second: int
    cemented_first: bool
    cemented_second: bool


def _glass_ref(optic: Optic, k: int) -> GlassRef:
    surface = optic.surfaces[k]
    reflective = bool(getattr(surface.interaction_model, "is_reflective", False))
    return GlassRef.from_material(surface.material_post, reflective=reflective)


def _is_glass(optic: Optic, k: int) -> bool:
    """Whether the space after surface ``k`` is a real, substitutable glass."""
    if not 0 < k < len(optic.surfaces) - 1:
        return False
    return _glass_ref(optic, k).kind in SUBSTITUTABLE_KINDS


def find_elements(optic: Optic) -> list[Element]:
    """Detect glass elements as consecutive glass-bounded surface pairs.

    A surface starts an element when the medium after it is glass. Two elements
    sharing a surface form a cemented group.

    Args:
        optic: The optic to scan.

    Returns:
        Elements in surface order.
    """
    elements = []
    for k in range(1, len(optic.surfaces) - 1):
        if _is_glass(optic, k):
            elements.append(
                Element(
                    k,
                    k + 1,
                    cemented_first=k > 1 and _is_glass(optic, k - 1),
                    cemented_second=_is_glass(optic, k + 1),
                )
            )
    return elements


def _curvature(optic: Optic, k: int) -> float:
    radius = getattr(optic.surfaces[k].geometry, "radius", math.inf)
    radius = float(np.ravel(be.to_numpy(radius))[0])
    return 0.0 if not math.isfinite(radius) or radius == 0.0 else 1.0 / radius


def _set_curvature(optic: Optic, k: int, c: float) -> None:
    optic.updater.set_radius(1.0 / c if abs(c) > _EPS else math.inf, k)


def _index(material: Any, wavelength: float) -> float:
    return float(np.ravel(be.to_numpy(material.n(wavelength)))[0])


def _media(optic: Optic, element: Element, wavelength: float) -> tuple[float, ...]:
    """Return ``(n_pre, n_element, n_post)`` at ``wavelength``."""
    surfaces = optic.surfaces
    pre = surfaces[element.first - 1].material_post
    return (
        _index(pre, wavelength),
        _index(surfaces[element.first].material_post, wavelength),
        _index(surfaces[element.second].material_post, wavelength),
    )


def element_power(optic: Optic, first: int, wavelength: float | None = None) -> float:
    """Return the thin-lens power of the element starting at surface ``first``.

    Args:
        optic: The optic.
        first: Index of the surface entering the glass.
        wavelength: Wavelength in micrometres; the primary one when None.

    Returns:
        ``(n - n_pre) c1 + (n_post - n) c2`` in 1/lens-units.
    """
    wl = optic.primary_wavelength if wavelength is None else wavelength
    element = Element(first, first + 1, False, False)
    n_pre, n_e, n_post = _media(optic, element, wl)
    return (n_e - n_pre) * _curvature(optic, first) + (n_post - n_e) * _curvature(
        optic, first + 1
    )


def constrained_curvatures(optic: Optic) -> set[int]:
    """Return surfaces whose curvature is set by a solve or a pickup.

    Args:
        optic: The optic.

    Returns:
        Surface indices that a curvature solve drives or a radius pickup targets.
    """
    locked: set[int] = set()
    for solve in getattr(optic.solves, "solves", []):
        if "Curvature" in type(solve).__name__ and hasattr(solve, "surface_idx"):
            locked.add(int(solve.surface_idx))
    for pickup in getattr(optic.pickups, "pickups", []):
        if getattr(pickup, "attr_type", None) == "radius":
            locked.add(int(pickup.target_surface_idx))
    return locked


def _image_gap_controlled(optic: Optic) -> bool:
    """Whether a solve already controls the last thickness (before the image)."""
    last = len(optic.surfaces) - 2
    for solve in getattr(optic.solves, "solves", []):
        name = type(solve).__name__
        if "QuickFocus" in name:
            return True
        if "Thickness" in name and getattr(solve, "surface_idx", None) == last:
            return True
    return False


def _range_note(material: Any, optic: Optic, k: int) -> str | None:
    try:
        span = material.spectral_range("n")
    except Exception:
        logger.debug("No spectral range for a glass.", exc_info=True)
        return None
    if span is None:
        return None
    wls = [float(w) for w in optic.wavelengths.get_wavelengths()]
    low, high = min(wls), max(wls)
    if span[0] <= low + 1e-9 and span[1] >= high - 1e-9:
        return None
    return (
        f"S{k}: glass data {span[0]:.3f}-{span[1]:.3f} um does not cover "
        f"{low:.3f}-{high:.3f} um; values clamped"
    )


def _solve_curvatures(
    optic: Optic,
    element: Element,
    phi_target: float,
    wavelength: float,
    locked: set[int],
    notes: list[str],
    flags: list[RowFlag],
) -> None:
    """Re-solve the curvatures of one element so its power equals ``phi_target``."""
    a, b = element.first, element.second
    held = [
        s
        for s, shared in ((a, element.cemented_first), (b, element.cemented_second))
        if shared or s in locked
    ]
    if any(s in locked for s in (a, b)):
        flags.append(RowFlag.SOLVE_LOCKED)
    if len(held) == 2 or any(s in locked for s in (a, b)):
        notes.append(f"power not held: S{held[0] if held else a} constrained")
        return
    n_pre, n_e, n_post = _media(optic, element, wavelength)
    p1, p2 = n_e - n_pre, n_post - n_e
    c1, c2 = _curvature(optic, a), _curvature(optic, b)
    if not held:
        unscaled = p1 * c1 + p2 * c2
        if abs(unscaled) < _EPS:
            if abs(phi_target) > _EPS:
                notes.append(f"power not held: S{a} has no curvature to scale")
            return
        scale = phi_target / unscaled
        _set_curvature(optic, a, c1 * scale)
        _set_curvature(optic, b, c2 * scale)
    elif held == [a]:
        if abs(p2) < _EPS:
            notes.append(f"power not held: S{b} cannot change power")
            return
        _set_curvature(optic, b, (phi_target - p1 * c1) / p2)
    else:
        if abs(p1) < _EPS:
            notes.append(f"power not held: S{a} cannot change power")
            return
        _set_curvature(optic, a, (phi_target - p2 * c2) / p1)


def substitute(
    optic: Optic,
    swaps: Mapping[int, GlassRef] | Iterable[tuple[int, GlassRef]],
    compensation: Compensation = Compensation.POWER_REFOCUS,
    powers: Mapping[int, float] | Iterable[tuple[int, float]] | None = None,
) -> tuple[Optic, list[str], RowFlag]:
    """Swap glasses on a deep copy and optionally hold power and focus.

    Args:
        optic: The source optic; it is never modified.
        swaps: ``surface -> GlassRef`` where ``surface`` is the first surface
            of the element (the one whose ``material_post`` changes).
        compensation: ``POWER_REFOCUS`` or ``RAW``.
        powers: Optional target element powers keyed by first surface (used by
            the glass finder). Elements listed here but not in ``swaps`` keep
            their glass. Ignored for ``RAW``.

    Returns:
        ``(optic_copy, notes, flags)``. ``flags`` may carry ``OUT_OF_RANGE`` and
        ``SOLVE_LOCKED``.

    Raises:
        ValueError: For mirrors, air, ideal-index or unknown materials (old or
            new), for surfaces that do not bound a glass element, or for glass
            references that cannot build a material.
    """
    work = copy.deepcopy(optic)
    notes, flags = substitute_in_place(work, swaps, compensation, powers)
    return work, notes, flags


def substitute_in_place(
    work: Optic,
    swaps: Mapping[int, GlassRef] | Iterable[tuple[int, GlassRef]],
    compensation: Compensation = Compensation.POWER_REFOCUS,
    powers: Mapping[int, float] | Iterable[tuple[int, float]] | None = None,
) -> tuple[list[str], RowFlag]:
    """Like :func:`substitute` but mutates ``work`` (use on a copy or in a transaction).

    Args:
        work: The optic to modify.
        swaps: ``surface -> GlassRef``.
        compensation: ``POWER_REFOCUS`` or ``RAW``.
        powers: Optional target element powers keyed by first surface.

    Returns:
        ``(notes, flags)``.

    Raises:
        ValueError: As :func:`substitute`; raised before anything is modified.
    """
    swap_map = dict(swaps)
    power_map = dict(powers) if powers is not None else {}
    wavelength = float(work.primary_wavelength)
    notes: list[str] = []
    flags = RowFlag.NONE
    extra: list[RowFlag] = []

    by_first = {e.first: e for e in find_elements(work)}
    keys = sorted(set(swap_map) | set(power_map))
    for k in keys:
        if k not in by_first:
            kind = (
                _glass_ref(work, k).kind.value
                if 0 < k < len(work.surfaces) - 1
                else "none"
            )
            raise ValueError(
                f"Surface {k} does not start a glass element (material: {kind}); "
                "substitution is not offered for mirrors, air and ideal indices."
            )
    for ref in swap_map.values():
        if ref.kind not in SUBSTITUTABLE_KINDS:
            raise ValueError(f"Cannot substitute a {ref.kind.value!r} glass.")

    hold = compensation is Compensation.POWER_REFOCUS
    phi_old = {k: element_power(work, k, wavelength) for k in keys}
    new_materials = {k: ref.to_material() for k, ref in swap_map.items()}
    for k, material in new_materials.items():
        work.updater.set_material(material, k)
        note = _range_note(material, work, k)
        if note:
            notes.append(note)
            flags |= RowFlag.OUT_OF_RANGE

    if hold:
        locked = constrained_curvatures(work)
        for k in keys:
            target = power_map.get(k, phi_old[k])
            _solve_curvatures(
                work, by_first[k], target, wavelength, locked, notes, extra
            )
        for flag in extra:
            flags |= flag
    work.updater.update()
    if hold and not _image_gap_controlled(work):
        work.updater.image_solve()
    return notes, flags
