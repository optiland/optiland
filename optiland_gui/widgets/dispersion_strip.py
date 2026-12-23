"""Dispersion strip: n(lambda) or dn/dlambda of the current and candidate glass.

Painted with ``QPainter`` over the system band widened by 20 %, with a tick
for every system wavelength. The current glass is drawn in the foreground
colour and the candidate in the teal accent.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.materials_model import _scalar
from optiland_gui.theme.tokens import MODES, resolve_tokens

if TYPE_CHECKING:
    from optiland_gui.services.materials_service import MaterialsService

logger = logging.getLogger(__name__)

SAMPLES = 80
BAND_MARGIN = 0.20


def _colors(mode: str) -> dict[str, str]:
    """Return the plot colours for *mode*, resolved from the design tokens."""
    t = resolve_tokens(mode if mode in MODES else "dark")
    return {
        "grid": t["plot-grid"],
        "text": t["text-muted"],
        "current": t["text-primary"],
        "candidate": t["badge-teal"],
    }


def sample_curve(material, wavelengths: np.ndarray, derivative: bool):
    """Return n (or dn/dlambda in 1/um) of a material, NaN where it fails."""
    n = np.full(len(wavelengths), np.nan)
    for i, wl in enumerate(wavelengths):
        try:
            value = _scalar(material.n(float(wl)))
        except Exception:
            logger.debug("No refractive index.", exc_info=True)
            value = None
        if value is not None:
            n[i] = value
    return np.gradient(n, wavelengths) if derivative else n


class _Canvas(QWidget):
    """The painted plot."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DispersionCanvas")
        self.setMinimumHeight(90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.theme = "dark"
        self.band: tuple[float, float] = (0.4, 0.7)
        self.ticks: list[float] = []
        self.wavelengths = np.linspace(*self.band, SAMPLES)
        self.curves: list[tuple[np.ndarray, str]] = []
        self.unit = "n"

    def sizeHint(self) -> QSize:
        return QSize(400, 110)

    def paintEvent(self, _event) -> None:
        colors = _colors(self.theme)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(48, 8, -10, -22)
        metrics = QFontMetrics(painter.font())
        finite = [c[np.isfinite(c)] for c, _ in self.curves if np.isfinite(c).any()]
        lo = min((c.min() for c in finite), default=0.0)
        hi = max((c.max() for c in finite), default=1.0)
        if hi - lo < 1e-9:
            lo, hi = lo - 0.5, hi + 0.5
        pad = (hi - lo) * 0.08
        lo, hi = lo - pad, hi + pad
        w0, w1 = self.wavelengths[0], self.wavelengths[-1]

        def to_point(wl: float, y: float) -> QPointF:
            return QPointF(
                area.left() + (wl - w0) / (w1 - w0) * area.width(),
                area.bottom() - (y - lo) / (hi - lo) * area.height(),
            )

        painter.setPen(QPen(QColor(colors["grid"]), 1))
        for i in range(5):
            y = lo + (hi - lo) * i / 4
            p = to_point(w0, y)
            painter.drawLine(QPointF(area.left(), p.y()), QPointF(area.right(), p.y()))
            painter.setPen(QColor(colors["text"]))
            painter.drawText(
                QRectF(0, p.y() - 8, 44, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{y:.4f}" if self.unit == "n" else f"{y:.3f}",
            )
            painter.setPen(QPen(QColor(colors["grid"]), 1))
        for wl in self.ticks:
            x = to_point(wl, lo).x()
            painter.setPen(QPen(QColor(colors["text"]), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            painter.setPen(QColor(colors["text"]))
            label = f"{wl:.3g}"
            painter.drawText(
                QPointF(x - metrics.horizontalAdvance(label) / 2, self.height() - 6),
                label,
            )
        for curve, role in self.curves:
            color = colors["candidate"] if role == "candidate" else colors["current"]
            path = QPainterPath()
            started = False
            for wl, value in zip(self.wavelengths, curve, strict=True):
                if not np.isfinite(value):
                    started = False
                    continue
                point = to_point(float(wl), float(value))
                if started:
                    path.lineTo(point)
                else:
                    path.moveTo(point)
                    started = True
            painter.setPen(QPen(QColor(color), 2))
            painter.drawPath(path)
        painter.end()


class DispersionStrip(QWidget):
    """Plot of the dispersion of the focused glass and the candidate."""

    def __init__(
        self, service: MaterialsService, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("DispersionStrip")
        self._service = service
        self.canvas = _Canvas(self)
        self.mode_button = QToolButton(self)
        self.mode_button.setText("dn/dλ")
        self.mode_button.setCheckable(True)
        self.mode_button.setToolTip("Switch between n(λ) and dn/dλ")
        self.legend = QLabel("", self)
        self.legend.setObjectName("MaterialsNote")
        header = QHBoxLayout()
        header.addWidget(self.legend, 1)
        header.addWidget(self.mode_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(header)
        layout.addWidget(self.canvas, 1)
        self.mode_button.toggled.connect(lambda _: self.refresh())
        service.candidateChanged.connect(self.refresh)
        service.focusChanged.connect(self.refresh)
        service.rowsChanged.connect(self.refresh)
        self.refresh()

    def set_theme(self, theme: str) -> None:
        """Re-theme without rebuilding."""
        self.canvas.theme = "light" if theme == "light" else "dark"
        self.canvas.update()

    def curves(self) -> list[tuple[str, np.ndarray]]:
        """Return the ``(role, values)`` curves currently drawn."""
        return [(role, c) for c, role in self.canvas.curves]

    def refresh(self, *_args) -> None:
        """Recompute the curves for the focused glass and the candidate."""
        service = self._service
        canvas = self.canvas
        system = service.system_wavelengths()
        if system:
            lo, hi = min(system), max(system)
            span = max(hi - lo, 0.05)
            canvas.band = (
                max(0.2, lo - BAND_MARGIN * span - 0.02),
                hi + BAND_MARGIN * span + 0.02,
            )
        canvas.ticks = system
        canvas.wavelengths = np.linspace(*canvas.band, SAMPLES)
        derivative = self.mode_button.isChecked()
        canvas.unit = "dn" if derivative else "n"
        canvas.curves = []
        names = []
        focus = service.focused_surface()
        material = service.current_material(focus) if focus is not None else None
        if material is not None:
            canvas.curves.append(
                (sample_curve(material, canvas.wavelengths, derivative), "current")
            )
            names.append(f"S{focus} current")
        candidate = service.candidate()
        if candidate is not None:
            try:
                canvas.curves.append(
                    (
                        sample_curve(
                            candidate.to_material(), canvas.wavelengths, derivative
                        ),
                        "candidate",
                    )
                )
                names.append(f"candidate {candidate.name}")
            except ValueError:
                pass
        self.legend.setText(
            ", ".join(names) if names else "Select a surface to see its dispersion."
        )
        canvas.update()
