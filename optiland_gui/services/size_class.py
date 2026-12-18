"""Viewport size-class classification for adaptive workspace layouts.

Classifies a logical pixel rectangle into ``"compact"``, ``"regular"`` or
``"wide"`` and resolves the effective class against the ``layout/size_class``
preference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from PySide6.QtCore import QRect
from PySide6.QtGui import QGuiApplication

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

SizeClass = Literal["compact", "regular", "wide"]

SIZE_CLASSES: tuple[SizeClass, ...] = ("compact", "regular", "wide")

#: Logical pixel thresholds for :func:`classify`.
COMPACT_MAX_WIDTH = 1440
COMPACT_MAX_HEIGHT = 860
WIDE_MIN_WIDTH = 2400


def classify(available_geometry: QRect) -> SizeClass:
    """Return the size class for *available_geometry* in logical pixels.

    Args:
        available_geometry: Logical pixel rectangle of the window or screen.

    Returns:
        ``"compact"`` when ``width < 1440`` or ``height < 860``, ``"wide"``
        when ``width >= 2400``, and ``"regular"`` otherwise.
    """
    width = available_geometry.width()
    height = available_geometry.height()
    if width < COMPACT_MAX_WIDTH or height < COMPACT_MAX_HEIGHT:
        return "compact"
    if width >= WIDE_MIN_WIDTH:
        return "wide"
    return "regular"


def resolve_size_class(pref_value: str | None, available_geometry: QRect) -> SizeClass:
    """Resolve the effective size class from a preference and geometry.

    Args:
        pref_value: Stored ``layout/size_class`` preference (``"auto"`` or an
            explicit class name).
        available_geometry: Logical pixel rectangle used when *pref_value* is
            ``"auto"`` or unrecognized.

    Returns:
        The resolved :data:`SizeClass`.
    """
    if pref_value in SIZE_CLASSES:
        return pref_value  # type: ignore[return-value]
    return classify(available_geometry)


def available_geometry_for(widget: QWidget | None) -> QRect:
    """Return the logical available geometry for *widget*'s screen.

    Falls back to the primary screen, or ``1600x900`` when headless without
    screens.
    """
    screen = widget.screen() if widget is not None else None
    if screen is None:
        screen = QGuiApplication.primaryScreen()
    if screen is not None:
        return screen.availableGeometry()
    return QRect(0, 0, 1600, 900)
