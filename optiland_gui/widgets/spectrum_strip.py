"""Wavelength colour mapping and a compact spectrum strip.

``wavelength_to_rgb`` maps a wavelength in micrometres to the colour the eye
sees; outside the visible band it returns ``None`` and ``wavelength_badge``
names the band instead ("UV" or "IR"). ``SpectrumStrip`` draws the visible
spectrum with a marker for every chosen wavelength so a system's spectral
coverage reads at a glance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Property as QtProperty
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Short-wavelength and long-wavelength limits of visible light, in micrometres.
VISIBLE_MIN_UM = 0.380
VISIBLE_MAX_UM = 0.750


def wavelength_to_rgb(wavelength_um: float) -> tuple[int, int, int] | None:
    """Return the display colour of a wavelength.

    Uses the standard piecewise-linear approximation with a gamma of 0.8 and
    an intensity roll-off toward both ends of the visible band.

    Args:
        wavelength_um: Wavelength in micrometres.

    Returns:
        An ``(r, g, b)`` tuple of 0-255 integers, or ``None`` when the
        wavelength is outside the visible band (380-750 nm).
    """
    nm = float(wavelength_um) * 1000.0
    if nm != nm or nm < 380.0 or nm > 750.0:
        return None
    if nm < 440.0:
        r, g, b = -(nm - 440.0) / 60.0, 0.0, 1.0
    elif nm < 490.0:
        r, g, b = 0.0, (nm - 440.0) / 50.0, 1.0
    elif nm < 510.0:
        r, g, b = 0.0, 1.0, -(nm - 510.0) / 20.0
    elif nm < 580.0:
        r, g, b = (nm - 510.0) / 70.0, 1.0, 0.0
    elif nm < 645.0:
        r, g, b = 1.0, -(nm - 645.0) / 65.0, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    if nm < 420.0:
        factor = 0.3 + 0.7 * (nm - 380.0) / 40.0
    elif nm > 700.0:
        factor = 0.3 + 0.7 * (750.0 - nm) / 50.0
    else:
        factor = 1.0
    return tuple(int(round(255.0 * (max(c, 0.0) * factor) ** 0.8)) for c in (r, g, b))


def wavelength_badge(wavelength_um: float) -> str:
    """Name the band of a wavelength that is not visible.

    Args:
        wavelength_um: Wavelength in micrometres.

    Returns:
        ``"UV"`` below 380 nm, ``"IR"`` above 750 nm, otherwise ``""``.
    """
    if wavelength_um < VISIBLE_MIN_UM:
        return "UV"
    if wavelength_um > VISIBLE_MAX_UM:
        return "IR"
    return ""


def wavelength_swatch(
    wavelength_um: float,
    width: int = 28,
    height: int = 14,
    text_color: QColor | None = None,
) -> QIcon:
    """Build a colour swatch icon for a wavelength.

    Visible wavelengths get a solid swatch of their colour. UV and IR
    wavelengths get a neutral, outlined swatch carrying the "UV" or "IR"
    badge.

    Args:
        wavelength_um: Wavelength in micrometres.
        width: Swatch width in pixels.
        height: Swatch height in pixels.
        text_color: Colour of the badge text and outline for non-visible bands.

    Returns:
        A ``QIcon`` holding the swatch.
    """
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    rect = QRectF(0.5, 0.5, width - 1.0, height - 1.0)
    rgb = wavelength_to_rgb(wavelength_um)
    if rgb is not None:
        painter.setBrush(QColor(*rgb))
        painter.setPen(QPen(QColor(0, 0, 0, 70), 1))
        painter.drawRoundedRect(rect, 3, 3)
    else:
        ink = text_color or QColor("#8B929B")
        painter.setBrush(QColor(ink.red(), ink.green(), ink.blue(), 40))
        painter.setPen(QPen(ink, 1, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(rect, 3, 3)
        font = painter.font()
        font.setPixelSize(max(8, height - 5))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(ink)
        painter.drawText(
            rect, Qt.AlignmentFlag.AlignCenter, wavelength_badge(wavelength_um)
        )
    painter.end()
    return QIcon(pixmap)


class SpectrumStrip(QWidget):
    """A visible-spectrum bar with a marker per chosen wavelength.

    The axis always covers the visible band and widens to include any
    wavelength outside it, so UV and IR choices stay on the strip. The
    primary wavelength gets a larger, outlined marker.

    Colours are read from Qt properties so a style sheet can theme the strip.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialise an empty strip.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("SpectrumStrip")
        self._wavelengths: list[float] = []
        self._primary = -1
        self._text = QColor("#8B929B")
        self._marker = QColor("#E6E8EB")
        self._outline = QColor("#4A4A4A")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(46)
        self.setMinimumWidth(80)

    # -- Qt properties settable from a style sheet ---------------------------
    def _get_text(self) -> QColor:
        return self._text

    def _set_text(self, color: QColor) -> None:
        self._text = QColor(color)
        self.update()

    def _get_marker(self) -> QColor:
        return self._marker

    def _set_marker(self, color: QColor) -> None:
        self._marker = QColor(color)
        self.update()

    def _get_outline(self) -> QColor:
        return self._outline

    def _set_outline(self, color: QColor) -> None:
        self._outline = QColor(color)
        self.update()

    textColor = QtProperty(QColor, _get_text, _set_text)  # noqa: N815
    markerColor = QtProperty(QColor, _get_marker, _set_marker)  # noqa: N815
    outlineColor = QtProperty(QColor, _get_outline, _set_outline)  # noqa: N815

    @property
    def wavelengths(self) -> list[float]:
        """list[float]: Wavelengths shown, in micrometres."""
        return list(self._wavelengths)

    @property
    def primary_index(self) -> int:
        """int: Index of the primary wavelength, or -1."""
        return self._primary

    def set_wavelengths(self, wavelengths: Sequence[float], primary: int = -1) -> None:
        """Set the wavelengths to mark.

        Args:
            wavelengths: Wavelengths in micrometres.
            primary: Index of the primary wavelength, or -1 for none.
        """
        self._wavelengths = [float(w) for w in wavelengths if float(w) > 0]
        self._primary = primary
        self.update()

    def axis_range(self) -> tuple[float, float]:
        """Return the wavelength span (micrometres) mapped onto the strip."""
        lo, hi = VISIBLE_MIN_UM, VISIBLE_MAX_UM
        if self._wavelengths:
            lo = min(lo, min(self._wavelengths) * 0.95)
            hi = max(hi, max(self._wavelengths) * 1.05)
        return lo, hi

    def sizeHint(self) -> QSize:  # noqa: N802
        """Return the preferred size."""
        return QSize(260, 46)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """Return the smallest useful size."""
        return QSize(80, 46)

    def paintEvent(self, event) -> None:  # noqa: N802, ANN001
        """Paint the spectrum bar, markers and axis labels."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, right = 4.0, self.width() - 4.0
        bar = QRectF(left, 3.0, max(right - left, 1.0), 16.0)
        lo, hi = self.axis_range()
        span = hi - lo

        def x_of(wl: float) -> float:
            return left + (wl - lo) / span * (right - left)

        clip = QPainterPath()
        clip.addRoundedRect(bar, 3, 3)
        painter.save()
        painter.setClipPath(clip)
        dim_uv, dim_ir = QColor(70, 50, 110), QColor(100, 40, 40)
        for px in range(int(bar.left()), int(bar.right()) + 1):
            wl = lo + (px - left) / (right - left) * span
            rgb = wavelength_to_rgb(wl)
            if rgb is not None:
                color = QColor(*rgb)
            else:
                color = dim_uv if wl < VISIBLE_MIN_UM else dim_ir
            painter.fillRect(QRectF(px, bar.top(), 1.0, bar.height()), color)
        painter.restore()
        painter.setPen(QPen(self._outline, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(bar, 3, 3)

        for index, wl in enumerate(self._wavelengths):
            x = x_of(wl)
            is_primary = index == self._primary
            top = bar.bottom() + 1.0
            size = 5.0 if is_primary else 3.5
            tri = QPainterPath()
            tri.moveTo(QPointF(x, top))
            tri.lineTo(QPointF(x - size, top + size * 1.6))
            tri.lineTo(QPointF(x + size, top + size * 1.6))
            tri.closeSubpath()
            painter.setPen(QPen(self._outline, 1) if is_primary else Qt.PenStyle.NoPen)
            painter.setBrush(self._marker if is_primary else self._text)
            painter.drawPath(tri)
            painter.setPen(QPen(self._marker, 2 if is_primary else 1))
            painter.drawLine(QPointF(x, bar.top()), QPointF(x, bar.bottom()))

        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(self._text)
        fm = QFontMetrics(font)
        y_text = self.height() - 2
        painter.drawText(QPointF(left, y_text), f"{lo:.2f} µm")
        label = f"{hi:.2f} µm"
        painter.drawText(QPointF(right - fm.horizontalAdvance(label), y_text), label)
        painter.end()
