"""NumPy CPU backend for Non-Sequential Raytracing.

Owns the forward fast-path Monte Carlo loop via ArrayBackend.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.nonsequential.backends._intersect import SceneIntersector
from optiland.nonsequential.backends.array_backend import ArrayBackend
from optiland.nonsequential.rng import NSQRng

if TYPE_CHECKING:
    import numpy as np

    from optiland.nonsequential.components.base import BaseComponent
    from optiland.nonsequential.ray_bundle import NSQRayBundle


class NumpyBackend(ArrayBackend):
    """CPU backend using NumPy for all array operations.

    This is the default fallback backend.  All ray data remains in host
    (CPU) memory throughout the simulation.  The full Monte Carlo trace loop
    lives in ArrayBackend; this class provides the NumPy-specific
    :meth:`intersect_scene` and RNG.

    Attributes:
        rng: Keyed PCG32 RNG (see :mod:`optiland.nonsequential.rng`).
        seed: RNG seed stored for internal use.
    """

    def __init__(self, seed: int | None = None) -> None:
        """Initialize NumpyBackend.

        Args:
            seed: Optional random seed for reproducibility.
        """
        self.seed = seed
        self.rng = NSQRng(seed)

    def intersect_scene(
        self,
        rays: NSQRayBundle,
        components: list[BaseComponent],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Find nearest intersection of each ray with all scene components.

        The trace loop itself uses the per-trace
        :class:`~optiland.nonsequential.backends._intersect.SceneIntersector`
        on its context; this standalone entry point builds one for the given
        components.

        Args:
            rays: Current ray bundle (NumPy arrays).
            components: List of scene components.

        Returns:
            ``(t_min, hit_normals, component_indices, hit_n_geom)``.
        """
        return SceneIntersector.from_components(components).intersect(rays)

    # The trace loop uses its per-trace SceneIntersector in place of this
    # method; a subclass that overrides it is honoured instead.
    intersect_scene._uses_scene_intersector = True

    def _maybe_compact(self, rays: NSQRayBundle) -> NSQRayBundle:
        """Compact dead rays after every bounce for the NumPy fast path.

        Removes rays where ``alive=False`` so subsequent intersection tests
        skip them, giving a significant speedup when many rays die early.

        Args:
            rays: Current ray bundle.

        Returns:
            Compacted ray bundle containing only alive rays.
        """
        return rays.compact()
