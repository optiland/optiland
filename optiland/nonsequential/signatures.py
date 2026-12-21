"""In-trace path signatures for the NSQ reference engines.

A ray's *signature* is the ordered list of the significant events on its path:
Fresnel reflections at refractive surfaces (total internal reflection
included), BSDF scatters and mirror reflections. Nominal transmissions are not
recorded, so a few slots cover real ghost and scatter paths. Each event is one
int32 code, ``(primitive_id << 2) | EventType``.

Signatures are bookkeeping: discrete, never differentiated and held in plain
NumPy on both engines, like the medium stack. They exist only while a trace
tracks paths. Otherwise every signature field of
:class:`~optiland.nonsequential.ray_bundle.NSQRayBundle` stays ``None`` and
each hook below returns at once.

Kramer Harrison, 2026
"""

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

from optiland.backend.utils import to_numpy

if TYPE_CHECKING:
    from optiland.nonsequential.ray_bundle import NSQRayBundle

DEFAULT_MAX_EVENTS = 8
MIN_MAX_EVENTS = 4
MAX_MAX_EVENTS = 16

# Marker for unused event slots and for "no significant event this bounce".
NO_EVENT = -1

_TYPE_BITS = 2


class EventType(IntEnum):
    """Significant event types, stored in the low two bits of an event code.

    Attributes:
        FRESNEL_R: Reflection (Fresnel or total internal) at a refractive
            surface.
        SCATTER_R: BSDF scatter back into the incidence medium, or any
            scatter at a mirror.
        SCATTER_T: BSDF scatter through a refractive surface.
        MIRROR_R: Specular reflection at a mirror.
    """

    FRESNEL_R = 0
    SCATTER_R = 1
    SCATTER_T = 2
    MIRROR_R = 3


def encode_event(primitive_id: int, event_type: EventType) -> int:
    """Pack a primitive index and an event type into one event code."""
    return (int(primitive_id) << _TYPE_BITS) | int(event_type)


def decode_event(code: int) -> tuple[int, EventType]:
    """Unpack an event code into ``(primitive_id, event_type)``."""
    return int(code) >> _TYPE_BITS, EventType(int(code) & ((1 << _TYPE_BITS) - 1))


def resolve_max_events(paths: bool | int) -> int:
    """Number of event slots per ray requested by the ``paths`` argument.

    Args:
        paths: ``True`` or ``False`` (the default count, 8), or an ``int``
            from 4 to 16.

    Returns:
        The slot count K.

    Raises:
        ValueError: If an integer count is out of range.
    """
    if isinstance(paths, bool | np.bool_) or paths == 0:
        return DEFAULT_MAX_EVENTS
    k = int(paths)
    if not MIN_MAX_EVENTS <= k <= MAX_MAX_EVENTS:
        raise ValueError(
            f"paths={paths!r}: the number of recorded events per ray must be "
            f"between {MIN_MAX_EVENTS} and {MAX_MAX_EVENTS} (or pass True for "
            f"the default, {DEFAULT_MAX_EVENTS})."
        )
    return k


def start_signatures(rays: NSQRayBundle, max_events: int) -> None:
    """Attach empty signature columns to freshly generated rays (in-place).

    Args:
        rays: Ray bundle.
        max_events: Event slots per ray, K.
    """
    n = rays.num_rays
    rays.sig_events = np.full((n, max_events), NO_EVENT, dtype=np.int32)
    rays.sig_len = np.zeros(n, dtype=np.uint8)
    rays.sig_overflow = np.zeros(n, dtype=bool)
    rays.touched = np.zeros(n, dtype=np.uint64)
    rays.event_type = np.full(n, NO_EVENT, dtype=np.int8)


def mark_event(
    rays: NSQRayBundle,
    hit_mask: object,
    event_type: EventType,
    where: object | None = None,
) -> None:
    """Declare the event the current interaction gives the selected rays.

    Called from ``BaseComponent.interact``. A no-op unless paths are tracked.

    Args:
        rays: Ray bundle.
        hit_mask: Rays hitting the component, shape (N,).
        event_type: The event.
        where: Optional further mask, shape (N,).
    """
    if rays.event_type is None:
        return
    mask = to_numpy(hit_mask).astype(bool)
    if where is not None:
        mask = mask & to_numpy(where).astype(bool)
    rays.event_type[mask] = int(event_type)


def mark_scatter(
    rays: NSQRayBundle, scatters: np.ndarray, transmitted: object | None = None
) -> None:
    """Declare a BSDF scatter, replacing the Fresnel or mirror event if any.

    Args:
        rays: Ray bundle.
        scatters: Rays routed through the BSDF lobe, shape (N,).
        transmitted: Rays the lobe sent into the far medium, shape (N,).
            ``None`` at a mirror, which has no far medium.
    """
    if rays.event_type is None:
        return
    rays.event_type[scatters] = int(EventType.SCATTER_R)
    if transmitted is not None:
        through = scatters & to_numpy(transmitted).astype(bool)
        rays.event_type[through] = int(EventType.SCATTER_T)


def commit_events(
    rays: NSQRayBundle, hit_mask: np.ndarray, primitive_id: int, touch_mask: int
) -> None:
    """Append the declared events of one primitive's hits to the signatures.

    Args:
        rays: Ray bundle; signature columns are updated in-place and the
            scratch ``event_type`` column is cleared for the hit rays.
        hit_mask: Rays that hit the primitive this bounce, shape (N,).
        primitive_id: Index of the primitive in ``SceneIR.primitives``.
        touch_mask: Bits to set in ``rays.touched`` for every hit ray.
    """
    if rays.event_type is None:
        return
    rows = np.flatnonzero(hit_mask)
    if touch_mask:
        rays.touched[rows] |= np.uint64(touch_mask)

    types = rays.event_type[rows]
    rays.event_type[rows] = NO_EVENT
    has_event = types != NO_EVENT
    rows, types = rows[has_event], types[has_event].astype(np.int32)

    full = rays.sig_len[rows] >= rays.sig_events.shape[1]
    rays.sig_overflow[rows[full]] = True
    rows, types = rows[~full], types[~full]
    rays.sig_events[rows, rays.sig_len[rows]] = (primitive_id << _TYPE_BITS) | types
    rays.sig_len[rows] += 1
