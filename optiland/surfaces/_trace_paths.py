"""The paths of a trace through the surfaces.

Kramer Harrison, 2026
"""

from __future__ import annotations

from contextlib import nullcontext, suppress
from typing import TYPE_CHECKING

from optiland import _epoch
from optiland._host_values import host_scope, on_scope_device
from optiland.materials import BaseMaterial
from optiland.propagation.homogeneous import HomogeneousPropagation

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

    from optiland.rays import BaseRays
    from optiland.surfaces.standard_surface import Surface


def _host_value_scope(
    surfaces: Sequence[Surface], rays: BaseRays
) -> AbstractContextManager[None]:
    """Return the host-value scope of a trace, or a null scope.

    The scope opens only for rays on a CUDA device. It holds the values that
    the trace checks in Python: the rotation angles of each coordinate
    system and of its reference systems, the radius of each geometry, and k
    of each homogeneous medium for the check any(k > 0). ``host_scope``
    copies them to the host in one device-to-host copy (see
    ``optiland._host_values``).

    Args:
        surfaces: The surfaces of the trace.
        rays: The rays of the trace.

    Returns:
        The host-value scope, or ``nullcontext()`` if the rays are not on a
        CUDA device.
    """
    if not on_scope_device(getattr(rays, "x", None)):
        return nullcontext()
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
