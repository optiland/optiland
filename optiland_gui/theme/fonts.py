"""Bundled font registration.

Inter (UI) and JetBrains Mono (code) ship as static TTFs under
``optiland_gui/resources/fonts``. Call :func:`load_fonts` after the
``QApplication`` exists and before the first widget is created.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication

from optiland_gui.theme import tokens as _tokens

logger = logging.getLogger(__name__)

FONTS_DIR = Path(__file__).resolve().parent.parent / "resources" / "fonts"
FONT_FILES: tuple[str, ...] = (
    "Inter-Regular.ttf",
    "Inter-Medium.ttf",
    "Inter-SemiBold.ttf",
    "JetBrainsMono-Regular.ttf",
)
UI_FAMILY = "Inter"
MONO_FAMILY = "JetBrains Mono"
FALLBACK_FAMILIES: tuple[str, ...] = (
    "Segoe UI",
    "SF Pro Text",
    "Cantarell",
    "sans-serif",
)


#: ``(application id, families)`` of the last registration, so a repeated call
#: for the same application does not register every font file again.
_loaded: tuple[int, list[str]] | None = None


def load_fonts() -> list[str]:
    """Register the bundled fonts with Qt (once per application).

    Returns:
        The font family names that were registered (empty if none loaded).
    """
    global _loaded
    app_id = id(QGuiApplication.instance())
    if _loaded is not None and _loaded[0] == app_id:
        return list(_loaded[1])
    families: list[str] = []
    for name in FONT_FILES:
        path = FONTS_DIR / name
        font_id = QFontDatabase.addApplicationFont(str(path))
        if font_id < 0:
            logger.warning("Could not load bundled font %s", path)
            continue
        for family in QFontDatabase.applicationFontFamilies(font_id):
            if family not in families:
                families.append(family)
    _loaded = (app_id, list(families))
    return families


def make_app_font(density: str = _tokens.DEFAULT_DENSITY) -> QFont:
    """Return the application font (Inter at ``font-size-md``).

    Tabular figures are enabled when Qt supports it (Qt 6.7 and later). If
    Inter is not available the family falls back to the first installed
    family of :data:`FALLBACK_FAMILIES`.

    Args:
        density: Sizing density that selects the base font size.

    Returns:
        The configured font.
    """
    size_px = int(_tokens.SIZING[density]["font-size-md"].removesuffix("px"))
    available = set(QFontDatabase.families())
    family = next(
        (f for f in (UI_FAMILY, *FALLBACK_FAMILIES) if f in available),
        FALLBACK_FAMILIES[-1],
    )
    font = QFont(family)
    font.setFamilies([family, *FALLBACK_FAMILIES])
    font.setPixelSize(size_px)
    if hasattr(font, "setFeature") and hasattr(QFont, "Tag"):
        font.setFeature(QFont.Tag("tnum"), 1)
    return font
