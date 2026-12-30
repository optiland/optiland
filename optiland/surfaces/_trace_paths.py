"""The paths of a trace through the surfaces, in the order they are tried.

``FULL_TRACE`` and ``RESUMED_TRACE`` are the only places that choose between
the paths. ``trace_along`` runs the first path of a list that can trace the
rays. The last path is the loop over ``Surface.trace``. It is the reference:
it traces everything, and each other path must give its bits, apart from the
sign bit of NaN. Code that needs the rays between two surfaces chooses nothing
and runs its own loop, for example ``RealRayTracer._trace`` and
``SequencedSurfaceGroup.trace``.

A path is a function ``path(surfaces, rays, record, final)``. It returns True
if ``rays`` and the records of ``surfaces`` hold the result, and False if the
next path must trace the rays. After False, ``rays`` is unchanged, but the
records of an earlier trace can be gone. A path is not asked beforehand
whether it can trace the rays, because the first two can find out only while
they run (for example the tolerance floor of an even asphere).

To add a path, write such a function and put it in the lists before the loop.
In ``FULL_TRACE``, ``_in_parts`` resets the records for itself and for the
paths after it. A path before it gets the records of the previous trace.

Kramer Harrison, 2026
"""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from optiland import _epoch
from optiland._host_values import host_scope, on_scope_device
from optiland.materials import BaseMaterial
from optiland.propagation.homogeneous import HomogeneousPropagation
from optiland.surfaces import _chunked_trace, _trace_plan
from optiland.surfaces._trace_plan import _CLEARED

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager
    from typing import TypeAlias

    from optiland.rays import BaseRays
    from optiland.surfaces._trace_plan import FinalPropagation
    from optiland.surfaces.standard_surface import Surface

    TracePath: TypeAlias = Callable[
        [Sequence[Surface], BaseRays, bool, FinalPropagation | None], bool
    ]


def trace_along(
    paths: Sequence[TracePath],
    surfaces: Sequence[Surface],
    rays: BaseRays,
    record: bool,
    final: FinalPropagation | None,
) -> None:
    """Trace ``rays`` through ``surfaces`` on the first path that can do it.

    Args:
        paths: The paths to try, in order: ``FULL_TRACE`` or
            ``RESUMED_TRACE``.
        surfaces: The surfaces to trace, in order.
        rays: The rays to trace. They are changed in place.
        record: Whether to store the ray state on each surface.
        final: The propagation past the last surface, or None. A path does it
            if it can and then sets ``final.applied``. Otherwise the caller
            must apply it (``final.finish``).
    """
    for path in paths:
        if path(surfaces, rays, record, final):
            return


def capture_records(surfaces: Sequence[Surface]) -> list[dict[str, object]]:
    """Return the records of the surfaces by name, one dict per surface.

    A trace gives a surface new arrays and does not write into the old ones,
    so the records are not copied.

    Args:
        surfaces: The surfaces to read.

    Returns:
        The records, for ``restore_records``.
    """
    return [
        {name: getattr(surface, name) for name in _CLEARED if hasattr(surface, name)}
        for surface in surfaces
    ]


def restore_records(
    surfaces: Sequence[Surface], records: Sequence[dict[str, object]]
) -> None:
    """Give the surfaces the records that ``capture_records`` returned.

    Args:
        surfaces: The first surfaces of those that were captured.
        records: The records, one dict per captured surface.
    """
    for surface, record in zip(surfaces, records, strict=False):
        for name, value in record.items():
            setattr(surface, name, value)


# The fast paths are looked up in their modules at each call, so that tests can
# replace trace_with_plan and trace_in_parts.


def _compiled_plan(
    surfaces: Sequence[Surface],
    rays: BaseRays,
    record: bool,
    final: FinalPropagation | None,
) -> bool:
    """Trace with the compiled plan (see ``optiland.surfaces._trace_plan``)."""
    return _trace_plan.trace_with_plan(surfaces, rays, record, final)


def _in_parts(
    surfaces: Sequence[Surface],
    rays: BaseRays,
    record: bool,
    _final: FinalPropagation | None,
) -> bool:
    """Trace a large bundle in parts (see ``optiland.surfaces._chunked_trace``)."""
    # trace_in_parts takes surfaces with reset records, and the paths after this
    # one rely on the reset too. It also frees the arrays of the previous trace
    # before this one allocates its own.
    for surface in surfaces:
        surface.reset()
    return _chunked_trace.trace_in_parts(surfaces, rays, record)


def _loop_with_host_copies(
    surfaces: Sequence[Surface],
    rays: BaseRays,
    record: bool,
    final: FinalPropagation | None,
) -> bool:
    """Run the loop on a CUDA device, where its checks read host copies."""
    if not on_scope_device(getattr(rays, "x", None)):
        return False
    with _host_value_scope(surfaces, rays):
        return _loop(surfaces, rays, record, final)


def _loop(
    surfaces: Sequence[Surface],
    rays: BaseRays,
    record: bool,
    _final: FinalPropagation | None,
) -> bool:
    """Trace the rays through one surface after the other: the reference."""
    for surface in surfaces:
        surface.trace(rays, record=record)
    return True


def _host_value_scope(
    surfaces: Sequence[Surface], rays: BaseRays
) -> AbstractContextManager[None]:
    """Return the host-value scope of a trace.

    The scope holds the values that the trace checks in Python: the rotation
    angles of each coordinate system and of its reference systems, the radius
    of each geometry, and k of each homogeneous medium for the check
    any(k > 0). ``host_scope`` copies them to the host in one device-to-host
    copy (see ``optiland._host_values``).

    Args:
        surfaces: The surfaces of the trace.
        rays: The rays of the trace, on a CUDA device.

    Returns:
        The host-value scope.
    """
    # The material memo of the epoch gives the trace the same k array again,
    # so the prefetch does not evaluate k a second time. The memo applies
    # when BaseMaterial._epoch_key gives a key: in an epoch, and for
    # wavelengths that do not require gradients.
    prefetch_k = (
        _epoch.current() is not None and BaseMaterial._epoch_key(rays.w, {}) is not None
    )
    scalars: list[object] = []
    absorption: list[object] = []
    for surface in surfaces:
        # A custom surface or geometry can lack these attributes.
        geometry = getattr(surface, "geometry", None)
        cs = getattr(geometry, "cs", None)
        while cs is not None:
            scalars += (cs.rx, cs.ry, cs.rz)
            cs = cs.reference_cs
        scalars.append(getattr(geometry, "radius", None))
        material = getattr(surface, "material_pre", None)
        model = getattr(material, "propagation_model", None)
        # The type check is exact: a subclass can override propagate() and
        # check another k.
        if prefetch_k and type(model) is HomogeneousPropagation:
            # If k() raises here, skip it. The trace calls k() again and
            # raises the error there.
            with suppress(Exception):
                absorption.append(model.material.k(rays.w))
    return host_scope(scalars, absorption)


# A trace through all surfaces, or all after the skipped ones.
FULL_TRACE: tuple[TracePath, ...] = (
    _compiled_plan,
    _in_parts,
    _loop_with_host_copies,
    _loop,
)
# A trace through a part of the surfaces: a finite-difference trace that starts
# from a snapshot of the rays, or a ray aiming trace that ends at the stop.
RESUMED_TRACE: tuple[TracePath, ...] = (_compiled_plan, _loop)
