"""The trace from the object to the stop that ray aiming repeats.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.rays import RealRays


def trace_to_stop(optic: Optic, rays: RealRays, start: int, stop: int) -> None:
    """Trace ``rays`` in place from surface ``start`` to the stop surface.

    The rays are trial rays, so the surfaces keep the records of the last
    trace, which the user may still read.

    Args:
        optic: The optical system.
        rays: The rays to trace. They are changed in place.
        start: The index of the first surface to trace: 0, or 1 for an object
            at infinity.
        stop: The index of the stop surface.
    """
    optic.ray_tracer._trace_range(rays, start, stop)
