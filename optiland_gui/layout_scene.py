"""What the layout viewers and their presenter remember between draws.

A viewer owns one scene object. ``layout_presenter`` draws into the viewer and
records the result here, so neither reads private attributes of the other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


class PreviewState:
    """Artists and geometry the live preview keeps between frames."""

    def __init__(self, ax: Any, theme: str, signature: tuple) -> None:
        self.ax = ax
        self.theme = theme
        self.signature = signature
        self.polygons = []  # (artist, current xy)
        self.lines = []
        self.ghost = []
        self.bounds = None  # fitted view target (x0, x1, y0, y1)
        self.keep = False
        self.anim = None
        self.start = None
        self.end = None
        self.start_view = None
        self.end_view = None


@dataclass
class LayoutScene2D:
    """State of the 2D canvas.

    Attributes:
        drawing: Whether the program is changing the axes. Limit changes at any
            other time come from the user.
        document_id: The document on the canvas, or ``None`` before the first draw.
        preserve_next: Keep the axis limits at the next draw.
        user_changed_view: Whether the user zoomed or panned away from the fit.
        chief_rays: ``(line, color, linewidth, zorder)`` of each chief ray, with
            its normal style.
        preview: The live preview on the canvas, or ``None``.
        decorate: Called with the data of every layout drawn, or ``None``.
    """

    drawing: bool = False
    document_id: Any = None
    preserve_next: bool = False
    user_changed_view: bool = False
    chief_rays: list[tuple] = field(default_factory=list)
    preview: PreviewState | None = None
    decorate: Callable[[dict], None] | None = None


@dataclass
class LayoutScene3D:
    """State of the 3D renderer.

    Attributes:
        document_id: The document in the renderer, or ``None`` before the first draw.
        actor_specs: ``(actor, mesh)`` pairs in the renderer, or ``None`` before
            the first draw.
    """

    document_id: Any = None
    actor_specs: list[tuple] | None = None
