"""Theme engine: owns mode, palette, density and motion settings.

The engine renders the QSS template and exposes token values to widgets
(through :func:`current_theme`). It can be constructed without a
``MainWindow``; token reads only touch :mod:`optiland_gui.theme.tokens`.
"""

from __future__ import annotations

import re
import threading

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor

from optiland_gui.theme import tokens as _tokens
from optiland_gui.theme.qss import _template_text, render_qss_text

_RGBA = re.compile(r"rgba?\(([^)]*)\)")


def parse_color(value: str) -> QColor:
    """Parse a token value into a :class:`~PySide6.QtGui.QColor`.

    Accepts ``#RRGGBB``, ``#AARRGGBB`` (Qt order) and ``rgb()``/``rgba()``
    strings where alpha is a 0-1 float or a 0-255 integer.

    Args:
        value: The colour string.

    Returns:
        The parsed colour (invalid ``QColor`` if *value* is not a colour).
    """
    m = _RGBA.fullmatch(value.strip())
    if not m:
        return QColor(value)
    parts = [p.strip() for p in m.group(1).split(",")]
    r, g, b = (int(float(p)) for p in parts[:3])
    alpha = 255
    if len(parts) > 3:
        a = parts[3]
        alpha = round(float(a) * 255) if "." in a else int(a)
    return QColor(r, g, b, alpha)


class ThemeEngine(QObject):
    """Holds theme state and renders the application stylesheet.

    Attributes:
        themeChanged: Emitted after any setting that changes tokens.
    """

    themeChanged = Signal()

    def __init__(
        self,
        mode: str = _tokens.DEFAULT_MODE,
        palette: str = _tokens.DEFAULT_PALETTE,
        density: str = _tokens.DEFAULT_DENSITY,
        reduce_motion: bool = False,
        parent: QObject | None = None,
    ) -> None:
        """Create an engine.

        Args:
            mode: ``"dark"`` or ``"light"``.
            palette: ``"A"`` or ``"B"``.
            density: ``"compact"`` or ``"comfortable"``.
            reduce_motion: If ``True`` motion durations are zero.
            parent: Optional Qt parent.
        """
        super().__init__(parent)
        self._mode = self._check(mode, _tokens.MODES, "mode")
        self._palette = self._check(palette, _tokens.PALETTE_NAMES, "palette")
        self._density = self._check(density, _tokens.DENSITIES, "density")
        self._reduce_motion = bool(reduce_motion)
        self._tokens = self._resolve()

    @staticmethod
    def _check(value: str, allowed: tuple[str, ...], what: str) -> str:
        if value not in allowed:
            raise ValueError(f"Unknown {what} {value!r}; expected one of {allowed}.")
        return value

    def _resolve(self) -> dict[str, str]:
        return _tokens.resolve_tokens(
            self._mode, self._palette, self._density, self._reduce_motion
        )

    def _update(self, **changes: object) -> None:
        old = (self._mode, self._palette, self._density, self._reduce_motion)
        for name, value in changes.items():
            setattr(self, name, value)
        if (self._mode, self._palette, self._density, self._reduce_motion) != old:
            self._tokens = self._resolve()
            self.themeChanged.emit()

    @property
    def mode(self) -> str:
        """Current mode, ``"dark"`` or ``"light"``."""
        return self._mode

    @property
    def palette(self) -> str:
        """Current palette name."""
        return self._palette

    @property
    def density(self) -> str:
        """Current density, ``"compact"`` or ``"comfortable"``."""
        return self._density

    @property
    def reduce_motion(self) -> bool:
        """Whether motion tokens are zero."""
        return self._reduce_motion

    @property
    def is_dark(self) -> bool:
        """``True`` when the mode is dark."""
        return self._mode == "dark"

    def set_mode(self, mode: str) -> None:
        """Set the mode (``"dark"`` or ``"light"``) and emit ``themeChanged``."""
        self._update(_mode=self._check(mode, _tokens.MODES, "mode"))

    def set_palette(self, palette: str) -> None:
        """Set the palette (``"A"`` or ``"B"``) and emit ``themeChanged``."""
        self._update(_palette=self._check(palette, _tokens.PALETTE_NAMES, "palette"))

    def set_density(self, density: str) -> None:
        """Set the density and emit ``themeChanged``."""
        self._update(_density=self._check(density, _tokens.DENSITIES, "density"))

    def set_reduce_motion(self, reduce_motion: bool) -> None:
        """Enable or disable reduced motion and emit ``themeChanged``."""
        self._update(_reduce_motion=bool(reduce_motion))

    def token(self, name: str) -> str:
        """Return the string value of token *name*.

        Raises:
            KeyError: If the token does not exist.
        """
        return self._tokens[name]

    def color(self, name: str) -> QColor:
        """Return token *name* as a :class:`~PySide6.QtGui.QColor`.

        Raises:
            KeyError: If the token does not exist.
        """
        return parse_color(self._tokens[name])

    def tokens(self) -> dict[str, str]:
        """Return a copy of every token for the current configuration."""
        return dict(self._tokens)

    def render_qss(self) -> str:
        """Render ``app.qss.tmpl`` for the current configuration.

        Raises:
            KeyError: If the template uses an undefined token.
        """
        return render_qss_text(_template_text(), self._tokens, self._mode)


_registry_lock = threading.Lock()
_registered: ThemeEngine | None = None
_default: ThemeEngine | None = None


def register_theme(engine: ThemeEngine) -> None:
    """Register *engine* as the one :func:`current_theme` returns."""
    global _registered
    with _registry_lock:
        _registered = engine


def unregister_theme(engine: ThemeEngine) -> None:
    """Unregister *engine* if it is the registered one."""
    global _registered
    with _registry_lock:
        if _registered is engine:
            _registered = None


def current_theme() -> ThemeEngine:
    """Return the registered engine, or a lazily created default engine."""
    global _default
    with _registry_lock:
        if _registered is not None:
            return _registered
        if _default is None:
            _default = ThemeEngine()
        return _default
