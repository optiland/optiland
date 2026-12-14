"""Shared setup for the NSQ 2D and 3D viewers.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.nonsequential.scene import NSQScene


class _RendererRegistryMixin:
    """Private mixin giving NSQ viewers a component-renderer registry.

    Subclasses set ``_RENDERER_DIM`` to ``"2D"`` or ``"3D"``.

    Attributes:
        scene: The NSQScene to visualize.
        _renderer_registry: Mapping from component class to renderer.
    """

    scene: NSQScene
    _renderer_registry: dict
    _RENDERER_DIM: str = "2D"

    def __init__(self, scene: NSQScene) -> None:
        """Initialize the viewer and register default renderers.

        Args:
            scene: The scene to visualize.
        """
        super().__init__(scene)
        self.scene = scene
        self._renderer_registry = {}
        self._register_default_renderers()

    def _register_default_renderers(self) -> None:
        """Register the built-in Lens, Doublet and Mirror renderers.

        The renderer classes are looked up by ``_RENDERER_DIM`` (``"2D"`` or
        ``"3D"``) in the renderer modules.
        """
        from optiland.nonsequential.components.doublet import Doublet  # noqa: PLC0415
        from optiland.nonsequential.components.lens import Lens  # noqa: PLC0415
        from optiland.nonsequential.components.mirror import Mirror  # noqa: PLC0415
        from optiland.nonsequential.visualization.renderers.lens import (  # noqa: PLC0415
            DoubletRenderer2D,
            DoubletRenderer3D,
            LensRenderer2D,
            LensRenderer3D,
        )
        from optiland.nonsequential.visualization.renderers.mirror import (  # noqa: PLC0415
            MirrorRenderer2D,
            MirrorRenderer3D,
        )

        renderers = {
            "2D": (LensRenderer2D, DoubletRenderer2D, MirrorRenderer2D),
            "3D": (LensRenderer3D, DoubletRenderer3D, MirrorRenderer3D),
        }
        lens_cls, doublet_cls, mirror_cls = renderers[self._RENDERER_DIM]
        self._renderer_registry[Lens] = lens_cls()
        self._renderer_registry[Doublet] = doublet_cls()
        self._renderer_registry[Mirror] = mirror_cls()
