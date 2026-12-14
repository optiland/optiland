"""WebGL glass map host: ``QWebEngineView`` + ``QWebChannel`` bridge.

Implements :class:`optiland_gui.services.glass_map_surface.MapSurface`. The page
lives in ``optiland_gui/resources/glass_map`` and is loaded from disk (no
network). Rendering, pan, zoom and hover run entirely in JavaScript; Python
only pushes scenes and receives interaction signals.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QUrl, Signal, Slot
from PySide6.QtWidgets import QLabel, QStackedLayout, QWidget

ASSET_DIR = Path(__file__).resolve().parent.parent / "resources" / "glass_map"
"""Directory holding the page and scripts."""


def _dumps(obj: Any) -> str:
    """Serialise to JSON, coercing numpy scalars and rejecting NaN to null."""

    def _default(o: Any) -> Any:
        if hasattr(o, "tolist"):
            return o.tolist()
        return str(o)

    text = json.dumps(obj, default=_default, allow_nan=True)
    return text.replace("NaN", "null").replace("Infinity", "null")


class GlassMapBridge(QObject):
    """Object registered on the web channel as ``bridge``; JS calls its slots."""

    readySignal = Signal()
    hovered = Signal(object)
    clicked = Signal(str)
    activated = Signal(str)
    markerDragged = Signal(int, float, float)
    markerReleased = Signal(int, float, float)
    contextLostSignal = Signal(str)

    @Slot()
    def ready(self) -> None:
        """Page finished booting and can accept calls."""
        self.readySignal.emit()

    @Slot(str)
    def hover(self, key: str) -> None:
        """Hover changed (empty string clears). Called from JS as ``hovered``."""
        self.hovered.emit(key or None)

    @Slot(str)
    def click(self, key: str) -> None:
        """A point was clicked."""
        self.clicked.emit(key)

    @Slot(str)
    def activate(self, key: str) -> None:
        """A point was double-clicked or Enter pressed."""
        self.activated.emit(key)

    @Slot(int, float, float)
    def drag(self, surface: int, x: float, y: float) -> None:
        """A marker is being dragged (scene coordinates)."""
        self.markerDragged.emit(surface, x, y)

    @Slot(int, float, float)
    def release(self, surface: int, x: float, y: float) -> None:
        """A marker drag ended (scene coordinates)."""
        self.markerReleased.emit(surface, x, y)

    @Slot(str)
    def contextLost(self, reason: str) -> None:
        """WebGL is unavailable or the context was lost."""
        self.contextLostSignal.emit(reason)


class GlassMapView(QWidget):
    """WebGL glass map implementing the ``MapSurface`` protocol.

    Signals: ``hovered(object)`` key or None, ``clicked(str)``,
    ``activated(str)``, ``markerDragged(int, float, float)`` and
    ``markerReleased(int, float, float)`` as ``(surface, nd, vd)``,
    ``fallbackRequested(str)`` reason, ``ready()`` page booted.

    Calls made before the page is ready are queued (last call per method wins)
    and replayed on ready. Drag coordinates arrive in scene axes; when the
    scene x axis is Vd they are swapped to ``(nd, vd)``.

    Args:
        parent: Parent widget.
        autoload: Load the page immediately. Pass False and call :meth:`load`
            later (lazy creation).
    """

    hovered = Signal(object)
    clicked = Signal(str)
    activated = Signal(str)
    markerDragged = Signal(int, float, float)
    markerReleased = Signal(int, float, float)
    fallbackRequested = Signal(str)
    ready = Signal()

    def __init__(self, parent: QWidget | None = None, autoload: bool = True) -> None:
        super().__init__(parent)
        self._ready = False
        self._failed = False
        self._queue: list[tuple[str, str]] = []
        self._swap_xy = True
        self._web: Any = None
        self._bridge = GlassMapBridge(self)
        self._bridge.readySignal.connect(self._on_ready)
        self._bridge.hovered.connect(self.hovered)
        self._bridge.clicked.connect(self.clicked)
        self._bridge.activated.connect(self.activated)
        self._bridge.markerDragged.connect(self._on_dragged)
        self._bridge.markerReleased.connect(self._on_released)
        self._bridge.contextLostSignal.connect(self._on_context_lost)

        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._skeleton = QLabel("Loading glass map...", self)
        self._skeleton.setObjectName("glassMapSkeleton")
        self._skeleton.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._stack.addWidget(self._skeleton)
        if autoload:
            self.load()

    # -- lifecycle ---------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        """True once the page signalled ready."""
        return self._ready

    def load(self) -> None:
        """Create the web view and load the page (idempotent)."""
        if self._web is not None or self._failed:
            return
        try:
            from PySide6.QtWebChannel import QWebChannel
            from PySide6.QtWebEngineWidgets import QWebEngineView
        except ImportError as exc:
            self._fail(f"QtWebEngine unavailable: {exc}")
            return
        self._web = QWebEngineView(self)
        self._channel = QWebChannel(self._web.page())
        self._channel.registerObject("bridge", self._bridge)
        self._web.page().setWebChannel(self._channel)
        self._web.loadFinished.connect(self._on_load_finished)
        self._stack.addWidget(self._web)
        self._web.load(QUrl.fromLocalFile(str(ASSET_DIR / "index.html")))

    def _fail(self, reason: str) -> None:
        if not self._failed:
            self._failed = True
            self.fallbackRequested.emit(reason)

    def _on_load_finished(self, ok: bool) -> None:
        if not ok:
            self._fail("glass map page failed to load")

    def _on_ready(self) -> None:
        self._ready = True
        self._stack.setCurrentWidget(self._web)
        queue, self._queue = self._queue, []
        for method, payload in queue:
            self._run(method, payload)
        self.ready.emit()

    def _on_context_lost(self, reason: str) -> None:
        self._fail(reason)

    def _on_dragged(self, surface: int, x: float, y: float) -> None:
        a, b = (y, x) if self._swap_xy else (x, y)
        self.markerDragged.emit(surface, a, b)

    def _on_released(self, surface: int, x: float, y: float) -> None:
        a, b = (y, x) if self._swap_xy else (x, y)
        self.markerReleased.emit(surface, a, b)

    # -- JS dispatch -------------------------------------------------------

    def _run_js(self, script: str) -> None:
        if self._web is not None:
            self._web.page().runJavaScript(script)

    def _run(self, method: str, payload: str) -> None:
        self._run_js(f"GM.call({json.dumps(method)}, {json.dumps(payload)});")

    def _dispatch(self, method: str, obj: Any) -> None:
        payload = _dumps(obj)
        if self._ready:
            self._run(method, payload)
            return
        self._queue = [q for q in self._queue if q[0] != method]
        self._queue.append((method, payload))

    # -- MapSurface --------------------------------------------------------

    def set_scene(self, scene: dict) -> None:
        """Replace all points, markers and axes."""
        x_axis = (scene.get("axes") or {}).get("x") or {}
        name = str(x_axis.get("key") or x_axis.get("label") or "vd").lower()
        self._swap_xy = name.startswith("v")
        self._dispatch("set_scene", scene)

    def set_theme(self, theme: dict) -> None:
        """Apply theme tokens without reloading the page."""
        self._dispatch("set_theme", theme)

    def highlight(self, keys: list[str]) -> None:
        """Emphasise these keys and fly to the first; empty clears."""
        self._dispatch("highlight", list(keys))

    def set_design_markers(self, markers: list[dict]) -> None:
        """Replace only the design markers."""
        self._dispatch("set_design_markers", list(markers))

    def set_drag_enabled(self, enabled: bool, reason: str = "") -> None:
        """Allow or forbid marker dragging; ``reason`` is shown on refusal."""
        self._dispatch("set_drag_enabled", {"enabled": bool(enabled), "reason": reason})
