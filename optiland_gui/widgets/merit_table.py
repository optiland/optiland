"""Building blocks for the merit-function and variables tables.

Pure helpers (names, contribution maths, search filtering) are kept free of Qt
widgets so they can be unit tested directly. The delegates and the summary
header draw the shared visual language of the Optimization panel: inline
contribution bars, a status dot and a position-in-range bar.
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QModelIndex, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.theme.engine import current_theme

ACCENT = "#007ACC"
BAD = "#E57373"
WARN = "#E0A030"

#: Per-theme colours used by the delegates (which paint without QSS).
THEME_COLORS = {
    "dark": {
        "track": "#33383D",
        "text": "#E0E0E0",
        "muted": "#8D969F",
        "bar": "#2F6FA3",
    },
    "light": {
        "track": "#E3E7EB",
        "text": "#212529",
        "muted": "#6C757D",
        "bar": "#5AA2D6",
    },
}

#: Category accent colours for the category column, as design-token names.
CATEGORY_COLORS = {
    "Paraxial": "info",
    "Aberration": "badge-amber",
    "Ray": "badge-teal",
    "Lens": "success",
}


def category_color(category: str, fallback: str = "text-muted") -> QColor:
    """Return the theme colour of an operand category.

    Args:
        category: Operand category name.
        fallback: Token used for an unknown category.

    Returns:
        The colour for the current theme.
    """
    return current_theme().color(CATEGORY_COLORS.get(category, fallback))


#: Readable names; unknown keys fall back to :func:`operand_display_name`'s rule.
_NAMES = {
    "f1": "Front focal length",
    "f2": "Back focal length",
    "F1": "Front focal point",
    "F2": "Back focal point",
    "P1": "Front principal plane",
    "P2": "Rear principal plane",
    "N1": "Front nodal point",
    "N2": "Rear nodal point",
    "EPD": "Entrance pupil diameter",
    "EPL": "Entrance pupil location",
    "XPD": "Exit pupil diameter",
    "XPL": "Exit pupil location",
    "magnification": "Magnification",
    "total_track": "Total track",
    "seidel": "Seidel coefficient",
    "TSC": "Transverse spherical",
    "SC": "Longitudinal spherical",
    "CC": "Sagittal coma",
    "TCC": "Transverse coma",
    "TAC": "Transverse astigmatism",
    "AC": "Longitudinal astigmatism",
    "TPC": "Transverse Petzval",
    "PC": "Petzval curvature",
    "DC": "Distortion",
    "TAchC": "Transverse axial color",
    "LchC": "Longitudinal color",
    "TchC": "Transverse lateral color",
    "rms_spot_size": "RMS spot size",
    "OPD_difference": "OPD difference",
    "AOI": "Angle of incidence",
    "clearance": "Clearance",
    "edge_thickness": "Edge thickness",
    "real_L": "Direction cosine L",
    "real_M": "Direction cosine M",
    "real_N": "Direction cosine N",
}


def operand_display_name(key: str) -> str:
    """Return a readable name for an operand type key.

    Args:
        key: Operand type key such as ``"rms_spot_size"``.

    Returns:
        A human readable name; ``"_sum"`` variants read as "<name> (sum)".
    """
    if key in _NAMES:
        return _NAMES[key]
    if key.endswith("_sum") and key[:-4] in _NAMES:
        return f"{_NAMES[key[:-4]]} (sum)"
    if key.startswith("real_") and key.endswith("_intercept"):
        return f"{key[5].upper()} intercept"
    if key.startswith("real_") and key.endswith("_intercept_lcs"):
        return f"{key[5].upper()} intercept (LCS)"
    text = key.replace("_", " ").strip()
    return text[:1].upper() + text[1:] if text else key


def operand_field_summary(definition: dict) -> str:
    """Return a short field/wavelength tag such as ``"Hy 0.7"`` (may be empty).

    Args:
        definition: Operand definition with an optional ``input_data`` dict.
    """
    data = definition.get("input_data") or {}
    parts = []
    for key in ("Hx", "Hy"):
        value = data.get(key)
        if isinstance(value, int | float) and value:
            parts.append(f"{key} {value:g}")
    if not parts and ("Hx" in data or "Hy" in data):
        parts.append("on axis")
    surface = data.get("surface_number")
    if surface is not None and not parts:
        parts.append(f"S{surface}")
    return " ".join(parts)


def operand_label(definition: dict) -> str:
    """Return a readable name plus its field tag, e.g. ``"RMS spot size · Hy 0.7"``."""
    name = operand_display_name(definition.get("type", ""))
    tag = operand_field_summary(definition)
    return f"{name} · {tag}" if tag else name


def filter_operand_types(
    query: str, categories: dict[str, list[str]]
) -> list[tuple[str, str]]:
    """Filter operand types by a type-ahead query.

    Every whitespace separated term must occur (case-insensitively) in the
    category, the key or the readable name. Prefix matches of the key or name
    sort first, then the original catalog order.

    Args:
        query: Text typed by the user; empty returns the whole catalog.
        categories: Mapping of category name to operand type keys.

    Returns:
        ``(category, type_key)`` pairs.
    """
    terms = query.lower().split()
    scored: list[tuple[int, int, str, str]] = []
    order = 0
    for category, keys in categories.items():
        for key in keys:
            order += 1
            name = operand_display_name(key).lower()
            haystack = f"{category.lower()} {key.lower()} {name}"
            if not all(term in haystack for term in terms):
                continue
            first = terms[0] if terms else ""
            rank = 0 if (key.lower().startswith(first) or name.startswith(first)) else 1
            scored.append((rank, order, category, key))
    scored.sort()
    return [(category, key) for _rank, _order, category, key in scored]


def summarize_operands(
    definitions: list[dict], rows: list[dict], top_n: int = 3
) -> dict[str, Any]:
    """Summarise the merit function for the header above the operand table.

    Args:
        definitions: Operand definitions (``type``, ``target``, ``weight``).
        rows: Preview rows aligned with ``definitions`` (``value``, ``state``,
            ``share`` in percent of the merit).
        top_n: Number of top contributors to list.

    Returns:
        A dict with ``count``, ``total`` (the merit ``sum((w*(v-t))**2)``
        estimated from the current values, or ``None``), ``top`` (list of
        ``(label, percent)``) and ``errors``.
    """
    total = 0.0
    have_total = bool(definitions)
    errors = 0
    shares: list[tuple[float, str]] = []
    for definition, row in zip(definitions, rows, strict=False):
        value = row.get("value")
        target = definition.get("target")
        weight = definition.get("weight", 1.0)
        if row.get("state") == "error" or row.get("error"):
            errors += 1
        if value is None or target is None or weight is None:
            have_total = False
        else:
            total += (float(weight) * (float(value) - float(target))) ** 2
        share = row.get("share")
        if share is not None and row.get("state") == "current":
            shares.append((float(share), operand_label(definition)))
    shares.sort(key=lambda pair: -pair[0])
    return {
        "count": len(definitions),
        "total": total if have_total else None,
        "top": [(label, pct) for pct, label in shares[:top_n]],
        "errors": errors,
    }


def order_by_share(rows: list[dict], count: int) -> list[int]:
    """Return operand indices ordered by descending contribution.

    Operands without a share keep their relative order after the ones with one.

    Args:
        rows: Preview rows (``share``/``state``).
        count: Number of operands.
    """

    def key(index: int) -> tuple[int, float, int]:
        row = rows[index] if index < len(rows) else {}
        share = row.get("share")
        if share is None or row.get("state") != "current":
            return (1, 0.0, index)
        return (0, -float(share), index)

    return sorted(range(count), key=key)


def fraction_in_range(
    value: float | None, low: float | None, high: float | None
) -> float | None:
    """Return the position of ``value`` within ``[low, high]`` as 0..1.

    Returns ``None`` when the range is open, degenerate or the value is
    unknown.
    """
    if value is None or low is None or high is None:
        return None
    try:
        value, low, high = float(value), float(low), float(high)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in (value, low, high)) or high <= low:
        return None
    return min(1.0, max(0.0, (value - low) / (high - low)))


def format_percent(share: float | None) -> str:
    """Format a contribution percentage for a cell."""
    return "—" if share is None else f"{share:.2f}"


# ---------------------------------------------------------------------------
# Icons
# ---------------------------------------------------------------------------


def draw_icon(kind: str, color: str = "#9AA7B5", size: int = 16) -> QIcon:
    """Draw a small line icon (``add``, ``remove``, ``copy``, ``wand``).

    Args:
        kind: Icon name.
        color: Stroke colour.
        size: Edge length in pixels.
    """
    scale = 2
    pix = QPixmap(size * scale, size * scale)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(scale, scale)
    pen = QPen(QColor(color), 1.5)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    c = size / 2
    if kind == "add":
        p.drawLine(QPointF(c, 3.5), QPointF(c, size - 3.5))
        p.drawLine(QPointF(3.5, c), QPointF(size - 3.5, c))
    elif kind == "remove":
        p.drawLine(QPointF(3.5, c), QPointF(size - 3.5, c))
    elif kind == "copy":
        p.drawRoundedRect(QRectF(5.5, 5.5, size - 9, size - 9), 2, 2)
        path = QPainterPath()
        path.moveTo(3.5, size - 6.5)
        path.lineTo(3.5, 3.5)
        path.lineTo(size - 6.5, 3.5)
        p.drawPath(path)
    elif kind == "wand":
        p.drawLine(QPointF(3.5, size - 3.5), QPointF(size - 5, 5))
        p.drawLine(QPointF(size - 4, 2.5), QPointF(size - 4, 5.5))
        p.drawLine(QPointF(size - 5.5, 4), QPointF(size - 2.5, 4))
    p.end()
    pix.setDevicePixelRatio(scale)
    return QIcon(pix)


# ---------------------------------------------------------------------------
# Delegates
# ---------------------------------------------------------------------------


def _draw_background(
    painter: QPainter, option: QStyleOptionViewItem, opt: QStyleOptionViewItem
) -> None:
    """Draw the cell's background and selection without its text."""
    widget = option.widget
    style = widget.style() if widget is not None else QApplication.style()
    style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)


class _ThemedDelegate(QStyledItemDelegate):
    """Delegate base that knows which theme palette to paint with."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.theme = "dark"

    def colors(self) -> dict[str, str]:
        """Return the active theme colours."""
        return THEME_COLORS.get(self.theme, THEME_COLORS["dark"])


class ShareBarDelegate(_ThemedDelegate):
    """Paints a horizontal contribution bar behind a right-aligned percentage.

    The bar length comes from the fraction (0..1) stored under
    ``Qt.UserRole``; the cell text is drawn on top unchanged.
    """

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Paint the selection background, bar and text."""
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        text = opt.text
        opt.text = ""
        _draw_background(painter, option, opt)
        fraction = index.data(Qt.ItemDataRole.UserRole)
        rect = QRectF(option.rect).adjusted(6, 7, -6, -7)
        palette = self.colors()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if fraction is not None and rect.width() > 4:
            painter.setPen(Qt.PenStyle.NoPen)
            track = QColor(palette["track"])
            painter.setBrush(track)
            painter.drawRoundedRect(rect, 3, 3)
            width = max(2.0, rect.width() * min(1.0, max(0.0, float(fraction))))
            bar = QRectF(rect.left(), rect.top(), width, rect.height())
            color = QColor(palette["bar"])
            if float(fraction) >= 0.5:
                color = QColor(WARN)
            color.setAlpha(190)
            painter.setBrush(color)
            painter.drawRoundedRect(bar, 3, 3)
        painter.setPen(QColor(palette["text"]))
        font = QFont(opt.font)
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        painter.setFont(font)
        painter.drawText(
            rect.adjusted(4, 0, -4, 0),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
            text,
        )
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        """Return a compact hint."""
        return QSize(84, 24)


class RangeBarDelegate(_ThemedDelegate):
    """Draws where a variable sits inside its bounds (fraction in UserRole)."""

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Paint a track with a marker; open ranges show a dashed track."""
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        _draw_background(painter, option, opt)
        fraction = index.data(Qt.ItemDataRole.UserRole)
        rect = QRectF(option.rect).adjusted(8, 0, -8, 0)
        if rect.width() < 12:
            return
        palette = self.colors()
        y = rect.center().y()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if fraction is None:
            pen = QPen(QColor(palette["muted"]), 1.0, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.restore()
            return
        fraction = float(fraction)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette["track"]))
        painter.drawRoundedRect(QRectF(rect.left(), y - 2, rect.width(), 4), 2, 2)
        x = rect.left() + rect.width() * fraction
        edge = fraction < 0.03 or fraction > 0.97
        painter.setBrush(QColor(WARN if edge else ACCENT))
        painter.drawEllipse(QPointF(x, y), 4.5, 4.5)
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        """Return a compact hint."""
        return QSize(80, 24)


class OperandTypeDelegate(_ThemedDelegate):
    """Draws a category dot, the readable name and the short code.

    The item text is the readable name. ``Qt.UserRole`` holds the category and
    ``Qt.UserRole + 1`` the short code shown muted on the right.
    """

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Paint the background, category dot, name and code."""
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        name = opt.text
        opt.text = ""
        _draw_background(painter, option, opt)
        category = index.data(Qt.ItemDataRole.UserRole) or ""
        code = index.data(Qt.ItemDataRole.UserRole + 1) or ""
        palette = self.colors()
        rect = QRectF(option.rect).adjusted(8, 0, -6, 0)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(category_color(category))
        painter.drawEllipse(QPointF(rect.left() + 3, rect.center().y()), 3.0, 3.0)
        text_rect = rect.adjusted(14, 0, 0, 0)
        painter.setFont(opt.font)
        code_font = QFont(opt.font)
        code_font.setPointSizeF(max(7.0, code_font.pointSizeF() - 1.5))
        code_width = 0.0
        if code and code != name:
            from PySide6.QtGui import QFontMetricsF

            code_width = QFontMetricsF(code_font).horizontalAdvance(code) + 6
            if code_width > text_rect.width() * 0.45:
                code_width = 0.0
        name_rect = text_rect.adjusted(0, 0, -code_width, 0)
        painter.setPen(QColor(palette["text"]))
        elided = painter.fontMetrics().elidedText(
            name, Qt.TextElideMode.ElideRight, int(name_rect.width())
        )
        painter.drawText(
            name_rect,
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            elided,
        )
        if code_width:
            painter.setFont(code_font)
            painter.setPen(QColor(palette["muted"]))
            painter.drawText(
                text_rect,
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
                code,
            )
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        """Return a compact hint."""
        return QSize(150, 24)


class NumberEditDelegate(_ThemedDelegate):
    """Numeric inline editor (spin box) that reports committed values.

    Signals:
        valueCommitted (int, int, float): ``(row, column, value)``.
    """

    valueCommitted = Signal(int, int, float)

    def __init__(
        self,
        decimals: int = 6,
        minimum: float = -1e9,
        maximum: float = 1e9,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._decimals = decimals
        self._range = (minimum, maximum)

    def createEditor(
        self, parent: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QWidget:
        """Create a spin box limited to the configured range."""
        editor = QDoubleSpinBox(parent)
        editor.setDecimals(self._decimals)
        editor.setRange(*self._range)
        editor.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        editor.setAlignment(Qt.AlignmentFlag.AlignRight)
        editor.setKeyboardTracking(False)
        return editor

    def setEditorData(self, editor: QWidget, index: QModelIndex) -> None:
        """Load the number stored in the cell."""
        try:
            editor.setValue(float(index.data(Qt.ItemDataRole.EditRole)))
        except (TypeError, ValueError):
            editor.setValue(0.0)

    def setModelData(self, editor: QWidget, model: Any, index: QModelIndex) -> None:
        """Report the committed value; the owner updates the model."""
        editor.interpretText()
        self.valueCommitted.emit(index.row(), index.column(), editor.value())

    def updateEditorGeometry(
        self, editor: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Fill the cell."""
        editor.setGeometry(option.rect)


# ---------------------------------------------------------------------------
# Summary header
# ---------------------------------------------------------------------------


class _ElidedLabel(QLabel):
    """A label that shrinks below its text width and elides with an ellipsis."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._full = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def minimumSizeHint(self) -> QSize:
        """Allow the layout to squeeze the chip."""
        return QSize(36, super().minimumSizeHint().height())

    def resizeEvent(self, event: Any) -> None:
        """Re-elide the text for the new width."""
        super().resizeEvent(event)
        margins = self.contentsMargins()
        available = self.width() - margins.left() - margins.right() - 20
        elided = self.fontMetrics().elidedText(
            self._full, Qt.TextElideMode.ElideRight, max(available, 10)
        )
        if elided != self.text():
            self.setText(elided)


class MeritSummary(QFrame):
    """Header above the operand table: total merit, count and top contributors."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MeritSummary")
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 6)
        root.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.lblTotal = QLabel("—")
        self.lblTotal.setObjectName("MeritSummaryTotal")
        self.lblCaption = QLabel("Merit  ·  0 operands")
        self.lblCaption.setObjectName("MeritSummaryCaption")
        self.lblCaption.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.lblErrors = QLabel("")
        self.lblErrors.setObjectName("MeritSummaryErrors")
        top.addWidget(self.lblTotal)
        top.addWidget(self.lblCaption, 1)
        top.addWidget(self.lblErrors)
        root.addLayout(top)
        self._chips = QHBoxLayout()
        self._chips.setSpacing(4)
        self._chips.setContentsMargins(0, 0, 0, 0)
        root.addLayout(self._chips)
        self._chip_labels: list[QLabel] = []

    @property
    def chip_texts(self) -> list[str]:
        """Text of the visible top-contributor chips."""
        return [c.text() for c in self._chip_labels]

    def set_summary(self, summary: dict[str, Any]) -> None:
        """Show a summary dict from :func:`summarize_operands`."""
        count = summary["count"]
        total = summary["total"]
        self.lblTotal.setText("—" if total is None else f"{total:.4g}")
        self.lblTotal.setToolTip(
            "Merit estimated from the current operand values (sum of squared "
            "weighted residuals)."
        )
        noun = "operand" if count == 1 else "operands"
        self.lblCaption.setText(f"Merit  ·  {count} {noun}")
        errors = summary["errors"]
        self.lblErrors.setText(f"{errors} failed" if errors else "")
        while self._chips.count():
            item = self._chips.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._chip_labels = []
        for label_text, pct in summary["top"]:
            chip = _ElidedLabel(f"{pct:.1f}%  {label_text}")
            chip.setObjectName("MeritChip")
            chip.setToolTip(f"{label_text}: {pct:.2f}% of the merit")
            self._chips.addWidget(chip, 1)
            self._chip_labels.append(chip)
        if not self._chip_labels:
            self._chips.addStretch(1)
