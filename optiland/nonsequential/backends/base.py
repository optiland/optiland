"""TracerBackend ABC for Non-Sequential Raytracing.

The backend owns the entire Monte Carlo trace loop, enabling future
alternative backends (e.g. an OptiX-based backend from ``optiland-rt``)
to plug in without modifying NSQTracer or NSQScene.

Kramer Harrison, 2026
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from optiland.nonsequential._utils import DEFAULT_BATCH_SIZE
from optiland.nonsequential.ir.scene_ir import IR_SCHEMA_VERSION

if TYPE_CHECKING:
    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.scene import NSQScene
    from optiland.nonsequential.tracer import SimulationResult


@dataclass(frozen=True)
class Unsupported:
    """One IR node a backend cannot trace.

    Attributes:
        node_path: Location of the node in the IR, e.g. ``"primitives[3]"``.
        reason: Why the backend cannot handle it.
    """

    node_path: str
    reason: str


class UnsupportedSceneError(ValueError):
    """Raised before tracing when a named backend cannot handle a scene.

    Attributes:
        backend: Name of the backend that refused the scene.
        unsupported: Every unsupported node found; none is omitted.
    """

    def __init__(self, backend: str, unsupported: list[Unsupported]) -> None:
        """Build the error; the message lists every unsupported node."""
        self.backend = backend
        self.unsupported = list(unsupported)
        lines = "\n".join(f"  - {u.node_path}: {u.reason}" for u in self.unsupported)
        super().__init__(
            f"Backend {backend!r} cannot trace this scene "
            f"({len(self.unsupported)} unsupported node(s)):\n{lines}"
        )


class TracerBackend(ABC):
    """Abstract backend for the NSQ Monte Carlo trace loop.

    The full simulation loop -- ray generation, intersection, interaction,
    detection -- is delegated to the backend implementation.
    ``NumpyBackend`` provides the default CPU implementation.  A future
    ``OptiXBackend`` from ``optiland-rt`` would replace the entire loop
    with NVIDIA OptiX kernel dispatch.

    New backends implement :meth:`trace` and are passed to
    ``NSQScene.trace(backend=...)`` or ``NSQTracer.trace(backend=...)``.

    Class attributes (all optional, with defaults):

    * ``supported_ir_versions``: inclusive ``(min, max)`` range of
      :attr:`~optiland.nonsequential.ir.scene_ir.SceneIR.schema_version` the
      backend accepts.
    * ``priority``: ordering for ``backend="auto"``; higher is tried first.
    * ``accepts_ir``: True if :meth:`trace` takes a keyword argument
      ``ir: SceneIR | None = None``. To call :meth:`unsupported`, the registry
      lowers the scene with ``lower(scene, strict=False)``. A backend that sets
      this flag receives that same IR and need not lower the scene again. It
      must still lower the scene itself when ``ir`` is None, which is the case
      when it is called directly. The IR describes the scene at the time of the
      call: use it for that trace only, because scenes are mutable. A backend
      that leaves the flag False is called without the argument.
    * ``supports_paths``: True if :meth:`trace` accepts ``paths`` and honours
      ``SensorIR.path_filter``. ``paths`` is passed only to such a backend;
      any other refuses a trace that needs path signatures.
    """

    supported_ir_versions: tuple[int, int] = (IR_SCHEMA_VERSION, IR_SCHEMA_VERSION)
    priority: int = 0
    accepts_ir: bool = False
    supports_paths: bool = False

    def unsupported(self, ir: SceneIR, *, requires_grad: bool) -> list[Unsupported]:
        """List every IR node this backend cannot trace.

        Called before tracing by ``backend="auto"`` and by named plugin
        backends. The default accepts everything, so existing subclasses keep
        working.

        Args:
            ir: The lowered scene.
            requires_grad: True if any IR parameter requires gradients.

        Returns:
            Unsupported nodes; empty if the backend can trace the whole scene.
        """
        return []

    @abstractmethod
    def trace(
        self,
        scene: NSQScene,
        num_rays: int,
        max_depth: int = 16,
        min_flux_fraction: float = 1e-6,
        batch_size: int = DEFAULT_BATCH_SIZE,
        seed: int | None = None,
        record_paths: bool | int = False,
        paths: bool | int = False,
    ) -> SimulationResult:
        """Run the full simulation and return results.

        Args:
            scene: The NSQScene to trace (provides flat surface/source/detector
                lists via :attr:`~NSQScene.surfaces`,
                :attr:`~NSQScene.sources`, :attr:`~NSQScene.detectors`).
            num_rays: Total number of rays to launch.
            max_depth: Maximum surface interactions per ray before
                termination.
            min_flux_fraction: Rays whose flux drops below
                ``min_flux_fraction * (total_flux / num_rays)`` are killed.
            batch_size: Number of rays per processing batch. Does not change the result,
                only the speed; see ``DEFAULT_BATCH_SIZE``.
            seed: RNG seed for reproducibility.
            record_paths: ``False`` records nothing, ``True`` records every
                ray's full phase-space path bounce-by-bounce, and a positive
                ``int`` records an approximately that-many-ray subset
                selected deterministically by ``ray_id`` hash --
                see :mod:`optiland.nonsequential.path_recording`.
            paths: ``True`` tracks each ray's path signature (its Fresnel
                reflections, scatters and mirror reflections, in order) and
                fills ``result.paths``. An ``int`` from 4 to 16 sets how many
                events are kept per ray (default 8). Detectors with a
                ``path_filter`` turn tracking on by themselves. See
                :mod:`optiland.nonsequential.paths`.

        Returns:
            :class:`~optiland.nonsequential.tracer.SimulationResult` with
            per-detector results and global statistics.
        """
