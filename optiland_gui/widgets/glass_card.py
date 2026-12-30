"""Glass Card and HUD of the Materials workspace.

The HUD sits above the card and shows the last preview (or "Select a
surface"). The card describes the candidate glass, or the current glass of
the focused surface when there is no candidate, with provenance badges on
each value, and offers Apply and Find partners.
"""

from __future__ import annotations

import html
import logging
import math
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.materials_model import (
    SUBSTITUTABLE_KINDS,
    GlassKind,
    GlassRef,
    PreviewResult,
)
from optiland_gui.theme.engine import current_theme
from optiland_gui.utils.variants import set_variant
from optiland_gui.widgets.design_glass_table import row_badges

if TYPE_CHECKING:
    from optiland_gui.services.materials_service import MaterialsService

logger = logging.getLogger(__name__)

#: ``(label, value column, provenance column, format)`` of the card grid.
FIELDS = (
    ("nd", "nd", "provenance_nd", "{:.5f}"),
    ("ne", "ne", "provenance_ne", "{:.5f}"),
    ("Vd", "vd", "provenance_vd", "{:.2f}"),
    ("Ve", "ve", "provenance_ve", "{:.2f}"),
    ("PgF", "pgf", "provenance_pgf", "{:.4f}"),
    ("ΔPgF", "dpgf", "provenance_dpgf", "{:+.4f}"),
    ("dn/dT (1/K)", "dn_dt", "provenance_dn_dt", "{:.2e}"),
    ("Density (g/cm³)", "density", "provenance_density", "{:.2f}"),
)
DASH = "—"
PROVENANCE_WORDS = ("catalog", "derived", "missing", "user", "model", "computed")


def _fmt(value, pattern: str) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DASH
    return pattern.format(number) if math.isfinite(number) else DASH


def _hud_colors() -> tuple[str, str, str]:
    """Return the (good, bad, muted) text colours of the current theme."""
    engine = current_theme()
    return (
        engine.token("success-text"),
        engine.token("danger-text"),
        engine.token("text-muted"),
    )


def hud_text(result: PreviewResult | None) -> str:
    """Return the plain-text HUD of a preview result."""
    if result is None:
        return ""
    if result.error:
        return f"Preview failed: {result.error}"
    chips = ["compensated (thin-lens)" if result.compensated else "raw"]
    if result.coarse:
        chips.append("coarse")
    lines = [
        f"{result.headline_name}: {_fmt(result.headline_before, '{:.4g}')} → "
        f"{_fmt(result.headline_after, '{:.4g}')}   [{', '.join(chips)}]",
        f"Δ axial {_fmt(result.d_axial, '{:+.3g}')}   "
        f"Δ lateral {_fmt(result.d_lateral, '{:+.3g}')}   "
        f"Δ secondary {_fmt(result.d_secondary, '{:+.3g}')}",
    ]
    if result.notes:
        lines.append("; ".join(result.notes))
    return "\n".join(lines)


def hud_html(result: PreviewResult | None) -> str:
    """Return the HUD as rich text: headline with a better/worse colour.

    Lower headline values (merit, RMS spot) are better, so a decrease is green
    and an increase red.
    """
    if result is None:
        return ""
    GOOD, BAD, MUTED = _hud_colors()  # noqa: N806
    if result.error:
        return (
            f'<span style="color:{BAD}">Preview failed: '
            f"{html.escape(result.error)}</span>"
        )
    delta = result.headline_delta
    colour = MUTED
    if math.isfinite(delta) and delta != 0:
        colour = GOOD if delta < 0 else BAD
    chips = ["compensated (thin-lens)" if result.compensated else "raw"]
    if result.coarse:
        chips.append("coarse")
    chip_html = " ".join(
        f'<span style="color:{MUTED}">[{html.escape(c)}]</span>' for c in chips
    )
    parts = [
        f"{html.escape(result.headline_name)}: "
        f"{_fmt(result.headline_before, '{:.4g}')} → "
        f'<b style="color:{colour}">{_fmt(result.headline_after, "{:.4g}")}</b> '
        f"({_fmt(delta, '{:+.3g}')}) {chip_html}",
        f"Δ axial {_fmt(result.d_axial, '{:+.3g}')} &nbsp; "
        f"Δ lateral {_fmt(result.d_lateral, '{:+.3g}')} &nbsp; "
        f"Δ secondary {_fmt(result.d_secondary, '{:+.3g}')}",
    ]
    if result.notes:
        parts.append(
            f'<span style="color:{MUTED}">{html.escape("; ".join(result.notes))}</span>'
        )
    return "<br>".join(parts)


class GlassCard(QWidget):
    """HUD plus card for one glass."""

    partnersRequested = Signal()

    def __init__(
        self, service: MaterialsService, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("GlassCard")
        self._service = service
        self._last_preview: PreviewResult | None = None

        self.hud = QLabel(self)
        self.hud.setObjectName("MaterialsHud")
        self.hud.setWordWrap(True)
        self.hud.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.title = QLabel(self)
        self.title.setObjectName("GlassCardTitle")
        self.subtitle = QLabel(self)
        self.subtitle.setObjectName("MaterialsNote")
        self.badges = QHBoxLayout()
        self.badges.setSpacing(4)
        self.grid = QGridLayout()
        self.grid.setColumnStretch(1, 1)
        metrics = self.fontMetrics()
        self._tag_width = (
            max(metrics.horizontalAdvance(w) for w in PROVENANCE_WORDS) + 16
        )
        self.range_label = QLabel(self)
        self.range_label.setObjectName("MaterialsNote")
        self.range_label.setWordWrap(True)
        self.message = QLabel(self)
        self.message.setObjectName("MaterialsNote")
        self.message.setWordWrap(True)

        self.apply_button = QPushButton("Apply", self)
        set_variant(self.apply_button, "primary")
        self.apply_button.clicked.connect(self._apply)
        self.partners_button = QPushButton("Find partners", self)
        set_variant(self.partners_button, "secondary")
        self.partners_button.setToolTip("Run the pair/triplet finder here.")
        self.partners_button.clicked.connect(self.partnersRequested)
        actions = QHBoxLayout()
        actions.addWidget(self.apply_button)
        actions.addWidget(self.partners_button)

        line = QFrame(self)
        line.setFrameShape(QFrame.Shape.HLine)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.hud)
        layout.addWidget(line)
        layout.addWidget(self.title)
        layout.addWidget(self.subtitle)
        layout.addLayout(self.badges)
        layout.addLayout(self.grid)
        layout.addWidget(self.range_label)
        layout.addLayout(actions)
        layout.addWidget(self.message)
        layout.addStretch(1)

        service.candidateChanged.connect(self.refresh)
        service.focusChanged.connect(self._on_focus)
        service.rowsChanged.connect(self.refresh)
        service.compensationChanged.connect(self.refresh)
        service.previewReady.connect(self._on_preview)
        self.refresh()

    # -- content --------------------------------------------------------

    def shown_ref(self) -> GlassRef | None:
        """Return the glass the card shows: candidate, else current glass."""
        candidate = self._service.candidate()
        if candidate is not None:
            return candidate
        focus = self._service.focused_surface()
        for row in self._service.rows():
            if row.surface == focus and row.ref.kind in SUBSTITUTABLE_KINDS:
                return row.ref
        return None

    def _on_preview(self, result: PreviewResult | None) -> None:
        self._last_preview = result
        self.refresh()

    def _on_focus(self, *_args) -> None:
        self._last_preview = None
        self.refresh()

    def refresh(self, *_args) -> None:
        """Rebuild the HUD, the card and the buttons."""
        focus = self._service.focused_surface()
        if self._last_preview is not None and focus is not None:
            self.hud.setText(hud_html(self._last_preview))
        else:
            self.hud.setText("Select a surface" if focus is None else "No preview yet")
        ref = self.shown_ref()
        self._fill(ref)
        row = next((r for r in self._service.rows() if r.surface == focus), None)
        can_apply = (
            ref is not None and row is not None and row.substitutable and ref != row.ref
        )
        self.apply_button.setText(
            f"Apply to S{focus}" if focus is not None else "Apply"
        )
        self.apply_button.setEnabled(bool(can_apply))
        if row is not None and not row.substitutable:
            self.apply_button.setToolTip("This surface has no glass to replace.")
        else:
            self.apply_button.setToolTip("")

    def _fill(self, ref: GlassRef | None) -> None:
        for layout in (self.badges, self.grid):
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    # Detach now: deleteLater alone leaves the old rows painted.
                    widget.hide()
                    widget.setParent(None)
                    widget.deleteLater()
        self.range_label.setText("")
        if ref is None:
            self.title.setText("No glass selected")
            self.subtitle.setText("Click a glass on the map to inspect it.")
            return
        self.title.setText(ref.name if ref.kind is not GlassKind.MODEL else "Model")
        self.subtitle.setText(ref.catalog or ref.label())
        entry = self._entry(ref)
        for i, (label, column, prov_column, pattern) in enumerate(FIELDS):
            if entry is not None:
                value = entry.get(column)
                provenance = str(entry.get(prov_column) or "missing")
            else:
                value = {"nd": ref.nd, "vd": ref.vd, "dpgf": ref.dpgf}.get(column)
                provenance = "model" if value is not None else "missing"
            text = _fmt(value, pattern)
            if text == DASH:
                provenance = "missing"
            self.grid.addWidget(QLabel(label), i, 0)
            self.grid.addWidget(QLabel(text), i, 1)
            tag = QLabel(provenance)
            tag.setObjectName("ProvenanceBadge")
            tag.setProperty("provenance", provenance)
            tag.setMinimumWidth(self._tag_width)
            self.grid.addWidget(tag, i, 2)
        if entry is not None:
            low, high = entry.get("lambda_min"), entry.get("lambda_max")
            band = self._service.system_wavelengths()
            text = f"Data {_fmt(low, '{:.3g}')}–{_fmt(high, '{:.3g}')} µm"
            if band:
                text += f"; system {min(band):.3g}–{max(band):.3g} µm"
            self.range_label.setText(text)
        row = next((r for r in self._service.rows() if r.ref == ref), None)
        if row is not None:
            for text, hue, tip in row_badges(row):
                badge = QLabel(text)
                badge.setObjectName("MaterialBadge")
                badge.setProperty("hue", hue)
                badge.setToolTip(tip)
                self.badges.addWidget(badge)
        self.badges.addStretch(1)

    def _entry(self, ref: GlassRef):
        if ref.kind not in (GlassKind.CATALOG, GlassKind.USER) or not ref.catalog:
            return None
        try:
            return self._service.table().lookup(ref.name, ref.catalog)
        except Exception:
            logger.debug("Glass not in the table.", exc_info=True)
            return None

    # -- actions --------------------------------------------------------

    def _apply(self) -> None:
        focus, ref = self._service.focused_surface(), self.shown_ref()
        if focus is None or ref is None:
            return
        self.message.setText("")
        try:
            self._service.apply([(focus, ref)])
        except NotImplementedError as exc:
            self.message.setText(str(exc))
        except ValueError as exc:
            self.message.setText(str(exc))
