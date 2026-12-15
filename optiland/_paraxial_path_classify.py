"""Entry-axis classification for :mod:`optiland.paraxial_path`.

Private helpers deciding whether the unfolded axial coordinate of a surface
chain equals global z (entry direction, mirror orientations).

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import optiland.backend as be
from optiland.paraxial_path import _AXIS_TOL, _float_converter

if TYPE_CHECKING:
    from collections.abc import Callable


def _entry_direction(frames: list) -> tuple[tuple, bool]:
    """Unit vector of the first leg, object vertex to first surface vertex.

    Read off the two vertices rather than off the object surface's own
    orientation: a tilted object plane does not steer the beam, so its
    normal is not the axis. An object at infinity leaves an infinite
    component in whichever axes the beam runs along, which carries the
    direction on its own once the finite components are dropped.

    Returns:
        ``(direction, degenerate)`` where ``degenerate`` is True when the
        +z default was used because there was nothing to read -- a lone
        surface, or an object sitting on top of the first surface.
    """
    default = (be.array(0.0), be.array(0.0), be.array(1.0))
    if len(frames) < 2:
        return default, True
    first, second = frames[0][0], frames[1][0]
    step = [second[k] - first[k] for k in range(3)]
    diverging = [bool(be.any(be.isinf(be.array(s)))) for s in step]
    if any(diverging):
        step = [
            be.sign(s) if is_inf else be.array(0.0)
            for s, is_inf in zip(step, diverging, strict=True)
        ]
    norm = be.sqrt(sum(s * s for s in step))
    if not bool(be.all(norm > _AXIS_TOL)):
        return default, True
    return tuple(s / norm for s in step), False


def _off_axis(vector: tuple) -> bool:
    """Whether a unit vector points anywhere but along +/-z."""
    return bool(abs(vector[0]) > _AXIS_TOL) or bool(abs(vector[1]) > _AXIS_TOL)


class _GlobalZClassification(NamedTuple):
    """Entry-direction facts that decide whether axial positions equal global z.

    Attributes:
        entry: Unit entry direction (after the virtual-object and
            decentered-first-surface overrides).
        degenerate_entry: True when the +z default was used for the entry.
        entry_off_axis: Whether the entry direction leaves the z axis.
        entry_negative_z: Whether the beam enters along -z.
        any_mirror_off_axis: Whether any reflective surface has an off-axis normal.
        positions_are_global_z: The combined predicate.
    """

    entry: tuple
    degenerate_entry: bool
    entry_off_axis: bool
    entry_negative_z: bool
    any_mirror_off_axis: bool
    positions_are_global_z: bool


def _runs_negative_z(entry: tuple, to_float: Callable) -> bool:
    """Whether the entry direction lies on the z axis and points toward -z."""
    return not _off_axis(entry) and to_float(entry[2]) < 0.0


def _leans_forward(entry: tuple, to_float: Callable) -> bool:
    """Whether the entry direction leaves the z axis while heading toward +z."""
    return _off_axis(entry) and to_float(entry[2]) > 0.0


def _classify_global_z(
    surfaces: list, frame_of: Callable[[int], tuple], mirrors: list[bool]
) -> _GlobalZClassification:
    """Classify the entry axis and mirror orientations of a surface chain.

    Shared by :func:`build_paraxial_path` and :func:`require_global_z_geometry`
    so both use one definition of ``positions_are_global_z``.

    Args:
        surfaces: Ordered surfaces, object surface first.
        frame_of: ``frame_of(k)`` returns ``(origin, axis)`` of surface ``k``
            in the GCS, exactly as ``surface.geometry.cs.frame_in_gcs``.
        mirrors: Per-surface reflective flags.

    Returns:
        The classification.
    """
    n = len(surfaces)
    to_float = _float_converter()
    head = [frame_of(k) for k in range(min(n, 3))]

    entry, degenerate_entry = _entry_direction(head)

    # A finite object authored past the first surface (a virtual object on a
    # +z chain) reads as a -z first leg off the vertices, but the beam still
    # travels +z. Only that exact historical case is overridden; a chain
    # whose physical legs also descend in z is a genuinely -z-entered system.
    object_is_infinite = (
        bool(getattr(surfaces[0], "is_infinite", False)) if n else False
    )
    finite_readable_entry = not object_is_infinite and not degenerate_entry
    if n >= 3 and finite_readable_entry and _runs_negative_z(entry, to_float):
        first_leg = [head[2][0][k] - head[1][0][k] for k in range(3)]
        leg_norm = be.sqrt(sum(s * s for s in first_leg))
        if bool(be.all(be.isfinite(leg_norm))) and to_float(leg_norm) > _AXIS_TOL:
            leg_dir = tuple(s / leg_norm for s in first_leg)
            if not _off_axis(leg_dir) and to_float(leg_dir[2]) > 0.0:
                entry = (be.array(0.0), be.array(0.0), be.array(1.0))

    # A transverse decenter of an untilted first surface tilts the vertex
    # chord but does not steer the beam.
    if (
        n >= 2
        and finite_readable_entry
        and _leans_forward(entry, to_float)
        and not (_off_axis(head[0][1]) or _off_axis(head[1][1]))
    ):
        entry = (be.array(0.0), be.array(0.0), be.array(1.0))

    any_mirror_off_axis = any(
        is_mirror and _off_axis(frame_of(k)[1]) for k, is_mirror in enumerate(mirrors)
    )
    entry_off_axis = _off_axis(entry)
    entry_negative_z = (not entry_off_axis) and n >= 2 and to_float(entry[2]) < 0.0

    positions_are_global_z = (
        not entry_off_axis and not entry_negative_z and not any_mirror_off_axis
    )
    return _GlobalZClassification(
        entry,
        degenerate_entry,
        entry_off_axis,
        entry_negative_z,
        any_mirror_off_axis,
        positions_are_global_z,
    )
