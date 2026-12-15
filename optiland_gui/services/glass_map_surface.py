"""Renderer-independent contract of the glass map.

Implementations: ``widgets.glass_map_view.GlassMapView`` (WebGL),
``widgets.glass_map_fallback.GlassMapFallback`` (matplotlib) and
:class:`FakeMapSurface` (tests). All consume the scene dict built by
``services.glass_map_scene``. Keys are ``"{catalog}/{name}"``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from PySide6.QtCore import QObject, Signal


@runtime_checkable
class MapSurface(Protocol):
    """What the Materials workspace needs from a glass map.

    Signals (Qt): ``hovered(object)`` key or None, ``clicked(str)`` key,
    ``activated(str)`` key (double-click or Enter), ``markerDragged(int,
    float, float)`` and ``markerReleased(int, float, float)`` as
    ``(surface, nd, vd)``, ``fallbackRequested(str)`` reason.
    """

    def set_scene(self, scene: dict) -> None:
        """Replace all points, markers and axes."""
        ...

    def set_theme(self, theme: dict) -> None:
        """Apply theme tokens (colour strings keyed by token name)."""
        ...

    def highlight(self, keys: list[str]) -> None:
        """Emphasise these points (search results); empty clears."""
        ...

    def set_design_markers(self, markers: list[dict]) -> None:
        """Replace only the design markers (scene ``markers`` format)."""
        ...

    def set_drag_enabled(self, enabled: bool, reason: str = "") -> None:
        """Allow or forbid marker dragging, with a reason shown on refusal."""
        ...


class FakeMapSurface(QObject):
    """In-memory ``MapSurface`` that records calls, for tests."""

    hovered = Signal(object)
    clicked = Signal(str)
    activated = Signal(str)
    markerDragged = Signal(int, float, float)
    markerReleased = Signal(int, float, float)
    fallbackRequested = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.scene: dict | None = None
        self.theme: dict | None = None
        self.highlighted: list[str] = []
        self.markers: list[dict] = []
        self.drag_enabled = True
        self.drag_reason = ""
        self.calls: list[str] = []

    def set_scene(self, scene: dict) -> None:
        """Record the scene."""
        self.calls.append("set_scene")
        self.scene = scene
        self.markers = list(scene.get("markers", []))

    def set_theme(self, theme: dict) -> None:
        """Record the theme."""
        self.calls.append("set_theme")
        self.theme = theme

    def highlight(self, keys: list[str]) -> None:
        """Record the highlighted keys."""
        self.calls.append("highlight")
        self.highlighted = list(keys)

    def set_design_markers(self, markers: list[dict]) -> None:
        """Record the markers."""
        self.calls.append("set_design_markers")
        self.markers = list(markers)

    def set_drag_enabled(self, enabled: bool, reason: str = "") -> None:
        """Record the drag state."""
        self.calls.append("set_drag_enabled")
        self.drag_enabled, self.drag_reason = enabled, reason
