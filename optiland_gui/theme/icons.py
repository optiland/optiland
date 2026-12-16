"""Themed SVG icons for the Optiland GUI.

SVG glyphs live in ``resources/icons/{lucide,optics,ui}`` and are drawn with
``stroke="currentColor"``. :func:`icon` renders a glyph with a theme token as
its colour and returns a :class:`~PySide6.QtGui.QIcon` with normal, active,
selected and disabled states.

Qt requirement: building the pixmaps needs a :class:`~PySide6.QtGui.QGuiApplication`.
Calling :func:`icon` before one exists is safe: it returns a null ``QIcon``
(and does not cache it) instead of aborting.
"""

from __future__ import annotations

import logging
import re
import tempfile
import weakref
from pathlib import Path

from PySide6.QtCore import QByteArray, QFile, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from optiland_gui.resources import resources_rc  # noqa: F401
from optiland_gui.theme.engine import current_theme, parse_color

logger = logging.getLogger(__name__)

__all__ = ["ICON_ALIASES", "icon", "icon_file", "icon_names", "clear_icon_cache"]

#: Resource folders searched, in order, for a glyph name.
_FOLDERS: tuple[str, ...] = ("optics", "ui", "lucide")

#: Application-level icon names mapped to glyph names (Lucide or custom).
ICON_ALIASES: dict[str, str] = {
    "add": "plus",
    "add_quick_action": "bookmark-plus",
    "analysis": "analysis",
    "brand_github": "github",
    "check_apply": "circle-check",
    "close": "x",
    "dash": "dash",
    "design": "design",
    "flash": "zap",
    "help": "circle-question-mark",
    "load_settings": "file-up",
    "materials": "materials",
    "maximize": "square",
    "maximize_restore": "restore",
    "menu": "menu",
    "minimize": "minus",
    "optimization": "optimization",
    "refresh": "refresh-cw",
    "run": "play",
    "run_all": "fast-forward",
    "save_settings": "file-down",
    "scripts": "scripts",
    "settings": "settings",
    "stop": "square",
    "terminal": "scripts",
    "tolerancing": "tolerancing",
    "tool": "wrench",
}

_SIZES: tuple[int, ...] = (16, 20, 24, 32, 48, 64)
_cache: dict[tuple, QIcon] = {}
_svg_cache: dict[str, str] = {}
_file_cache: dict[tuple, str] = {}
_hooked_engines: weakref.WeakSet = weakref.WeakSet()
_file_dir: Path | None = None


def _resolve(name: str) -> str:
    return ICON_ALIASES.get(name, name)


def _resource_path(name: str) -> str | None:
    """Return the ``:/icons`` path of glyph *name*, or ``None`` if absent."""
    glyph = _resolve(name).removesuffix(".svg")
    for folder in _FOLDERS:
        path = f":/icons/{folder}/{glyph}.svg"
        if QFile.exists(path):
            return path
    return None


def _svg_source(path: str) -> str:
    text = _svg_cache.get(path)
    if text is None:
        f = QFile(path)
        if not f.open(QIODevice.OpenModeFlag.ReadOnly):
            raise OSError(f"cannot open {path}")
        text = bytes(f.readAll().data()).decode("utf-8")
        f.close()
        _svg_cache[path] = text
    return text


def _tinted(svg: str, color_hex: str) -> bytes:
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    return svg.replace("currentColor", color_hex).encode("utf-8")


def _render(data: bytes, px: int, opacity: float = 1.0) -> QPixmap:
    renderer = QSvgRenderer(QByteArray(data))
    image = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setOpacity(opacity)
    renderer.render(painter)
    painter.end()
    return QPixmap.fromImage(image)


def _resolved_tokens(mode: str | None):
    """Return ``(mode, palette, tokens)`` honouring an explicit *mode*."""
    from optiland_gui.theme import tokens as _tokens

    engine = current_theme()
    use_mode = mode or engine.mode
    toks = _tokens.resolve_tokens(
        use_mode, engine.palette, engine.density, engine.reduce_motion
    )
    return use_mode, engine.palette, toks


def clear_icon_cache() -> None:
    """Drop every cached icon and tinted-file path (e.g. after a theme change)."""
    _cache.clear()
    _file_cache.clear()


def _hook(engine) -> None:
    if engine not in _hooked_engines:
        _hooked_engines.add(engine)
        engine.themeChanged.connect(clear_icon_cache)


def icon(
    name: str,
    role: str = "text-secondary",
    *,
    size: int | None = None,
    mode: str | None = None,
) -> QIcon:
    """Return a themed icon.

    The glyph is recoloured with the colour token *role* for the normal state,
    ``accent`` for the active and selected states and ``text-disabled`` for
    the disabled state. Results are cached per ``(name, role, mode, palette,
    size)`` and the cache is cleared when the registered theme changes.

    Args:
        name: Application icon name (see :data:`ICON_ALIASES`) or a glyph file
            name from ``resources/icons/{optics,ui,lucide}`` (no extension).
        role: Colour token for the normal state.
        size: Optional logical edge in px; default renders 16-64 px.
        mode: Optional ``"dark"``/``"light"`` override. Defaults to the mode
            of the current theme engine.

    Returns:
        The icon, or a null ``QIcon`` (with a logged warning) if *name* is
        unknown, or if no ``QGuiApplication`` exists yet.
    """
    if QGuiApplication.instance() is None:
        return QIcon()
    engine = current_theme()
    _hook(engine)
    use_mode, palette, toks = _resolved_tokens(mode)
    key = (name, role, use_mode, palette, size)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    path = _resource_path(name)
    if path is None:
        logger.warning("Unknown icon name %r", name)
        return QIcon()
    source = _svg_source(path)
    result = QIcon()
    sizes = (size, size * 2) if size else _SIZES
    states = (
        (QIcon.Mode.Normal, role),
        (QIcon.Mode.Active, "accent"),
        (QIcon.Mode.Selected, "accent"),
        (QIcon.Mode.Disabled, "text-disabled"),
    )
    for qmode, token in states:
        c = parse_color(toks[token])
        data = _tinted(source, c.name())
        for px in sizes:
            result.addPixmap(_render(data, px, c.alphaF()), qmode, QIcon.State.Off)
    _cache[key] = result
    return result


def icon_file(
    name: str, role: str = "text-secondary", *, mode: str | None = None
) -> str:
    """Write a tinted SVG to a temp file and return its path for QSS ``url()``.

    Args:
        name: Icon name as for :func:`icon`.
        role: Colour token.
        mode: Optional mode override.

    Returns:
        Forward-slash path of the tinted SVG, or ``""`` if *name* is unknown.
    """
    global _file_dir
    use_mode, palette, toks = _resolved_tokens(mode)
    key = (name, role, use_mode, palette)
    if key in _file_cache:
        return _file_cache[key]
    path = _resource_path(name)
    if path is None:
        return ""
    if _file_dir is None:
        _file_dir = Path(tempfile.mkdtemp(prefix="optiland_icons_"))
    out = _file_dir / f"{_resolve(name)}-{role}-{use_mode}-{palette}.svg"
    out.write_bytes(_tinted(_svg_source(path), parse_color(toks[role]).name()))
    _file_cache[key] = out.as_posix()
    return _file_cache[key]


def icon_names() -> list[str]:
    """Return every glyph name available in the bundled icon folders."""
    names: set[str] = set()
    from PySide6.QtCore import QDir

    for folder in _FOLDERS:
        for entry in QDir(f":/icons/{folder}").entryList(["*.svg"]):
            names.add(entry.removesuffix(".svg"))
    return sorted(names)
