"""Smart glass picker popover for the Lens Editor and Surface Inspector.

``GlassPicker`` is a keyboard-first popover. It opens while typing, on F4 or
Ctrl+Space, and ranks glasses from a :class:`GlassIndex`. It works on its own:
the glass index, palette, preview request and the receiver of the result are
all injected, so the Materials service can be wired in later.

``GlassPickerHost`` attaches one picker to a ``QLineEdit`` (a table cell
editor or an inspector field) and forwards the keys the picker needs.

See ``SPEC_materials_GUI_20261214.md`` section 10.5.
"""

from __future__ import annotations

import contextlib
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QModelIndex,
    QObject,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QFontMetrics, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.materials_model import GlassKind, GlassRef, Palette

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland_gui.services.material_library import GlassHit, GlassIndex
    from optiland_gui.services.materials_model import PreviewResult

#: Badge ids and their fill / text colours. Own hues, never selection blue.
BADGE_COLORS: dict[str, tuple[str, str]] = {
    "ambiguous": ("#F2B84B", "#1E1F22"),
    "out_of_range": ("#E5484D", "#FFFFFF"),
    "user": ("#9B7BE8", "#FFFFFF"),
    "model": ("#2BB5A3", "#0F1E1C"),
    "no_nd": ("#7A828C", "#FFFFFF"),
    "status": ("#5B6672", "#FFFFFF"),
}
BADGE_LABELS = {
    "ambiguous": "AMBIGUOUS",
    "out_of_range": "OUT OF RANGE",
    "user": "user",
    "model": "model",
    "no_nd": "no nd",
}
BADGE_TIPS = {
    "ambiguous": "This name exists in several catalogs. Click to list them.",
    "out_of_range": "Data does not cover the whole system wavelength band.",
    "user": "Glass from a user catalog.",
    "model": "Model glass defined by nd and Vd.",
    "no_nd": "No nd is known; the glass can still be applied.",
}

#: Largest number of rows listed in the empty-query sections.
SECTION_SIZE = 8
RESULT_CAP = 50
_PAIR = re.compile(r"^\s*(\d+\.?\d*|\.\d+)\s*[/,]\s*(\d+\.?\d*|\.\d+)\s*$")
_NUMBER = re.compile(r"^\s*(\d+\.?\d*|\.\d+)\s*$")


# ---------------------------------------------------------------------------
# Query parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedQuery:
    """Result of :func:`parse_query`.

    Attributes:
        kind: ``"empty"``, ``"name"``, ``"air"``, ``"mirror"``, ``"ideal"``
            or ``"model"``.
        text: The stripped query.
        ref: The glass the query denotes directly (air, mirror, ideal, model).
    """

    kind: str
    text: str
    ref: GlassRef | None = None


def parse_query(text: str) -> ParsedQuery:
    """Interpret what the user typed in the material field.

    ``air``, ``mirror``, a number (ideal index) and ``n/V`` or ``n,V``
    (model glass, e.g. ``1.62/36``) are recognised; anything else is a
    glass name to search for.

    Args:
        text: The raw text.

    Returns:
        The parsed query.
    """
    stripped = text.strip()
    low = stripped.lower()
    if not stripped:
        return ParsedQuery("empty", "")
    if low == "air":
        return ParsedQuery("air", stripped, GlassRef(GlassKind.AIR, "Air", None, 1.0))
    if low == "mirror":
        return ParsedQuery(
            "mirror", stripped, GlassRef(GlassKind.MIRROR, "Mirror", None)
        )
    pair = _PAIR.match(stripped)
    if pair:
        nd, vd = float(pair.group(1)), float(pair.group(2))
        if 1.0 <= nd <= 3.5 and 0.0 < vd <= 1000.0:
            return ParsedQuery(
                "model", stripped, GlassRef(GlassKind.MODEL, "Model", None, nd, vd)
            )
    number = _NUMBER.match(stripped)
    if number:
        n = float(number.group(1))
        if math.isclose(n, 1.0):
            return ParsedQuery(
                "air", stripped, GlassRef(GlassKind.AIR, "Air", None, 1.0)
            )
        if 1.0 < n <= 5.0:
            return ParsedQuery(
                "ideal", stripped, GlassRef(GlassKind.IDEAL, "Ideal", None, n)
            )
    return ParsedQuery("name", stripped)


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


@dataclass
class PickerRow:
    """One line of the result list.

    Attributes:
        ref: The glass, or None for a section header.
        header: Section title when this is a header row.
        badges: Badge ids from :data:`BADGE_COLORS`.
        status_text: Text of the ``"status"`` badge, if any.
        dimmed: Whether the glass is outside the palette.
        tier: Match tier of the search hit, or -1.
        delta: Text of the cached preview headline, or None.
    """

    ref: GlassRef | None = None
    header: str = ""
    badges: tuple[str, ...] = ()
    status_text: str = ""
    dimmed: bool = False
    tier: int = -1
    delta: str | None = None
    tooltip: str = ""

    @property
    def selectable(self) -> bool:
        """Whether the row can be chosen."""
        return self.ref is not None

    @property
    def key(self) -> str:
        """Identity of the glass of this row."""
        return "" if self.ref is None else f"{self.ref.kind.value}:{self.ref.key}"


_ROLE_ROW = Qt.UserRole + 1


class _RowModel(QAbstractListModel):
    """List model over :class:`PickerRow`."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.rows: list[PickerRow] = []

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() else len(self.rows)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole) -> Any:
        if not index.isValid() or not 0 <= index.row() < len(self.rows):
            return None
        row = self.rows[index.row()]
        if role == _ROLE_ROW:
            return row
        if role == Qt.DisplayRole:
            return row.header or (row.ref.label() if row.ref else "")
        if role == Qt.ToolTipRole:
            return row.tooltip or None
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        row = self.rows[index.row()] if index.isValid() else None
        if row is None or not row.selectable:
            return Qt.ItemIsEnabled
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable

    def set_rows(self, rows: list[PickerRow]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def refresh_row(self, i: int) -> None:
        idx = self.index(i)
        self.dataChanged.emit(idx, idx)


# ---------------------------------------------------------------------------
# Delegate
# ---------------------------------------------------------------------------

_ROW_HEIGHT = 28
_HEADER_HEIGHT = 20
_THUMB = QSize(30, 18)
_COLUMNS = (("nd", 56), ("Vd", 44), ("ΔPgF", 56))


def _thumbnail_point(nd: float | None, vd: float | None, rect: QRectF) -> QPoint | None:
    """Return the dot position of a glass in the nd-Vd thumbnail."""
    if nd is None or vd is None:
        return None
    x = (95.0 - min(max(vd, 15.0), 95.0)) / 80.0  # Vd axis runs backwards
    y = (2.05 - min(max(nd, 1.4), 2.05)) / 0.65
    return QPoint(
        round(rect.left() + 3 + x * (rect.width() - 6)),
        round(rect.top() + 3 + y * (rect.height() - 6)),
    )


class _RowDelegate(QStyledItemDelegate):
    """Paints picker rows; also answers badge hit tests."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.hover_row = -1

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        row: PickerRow = index.data(_ROLE_ROW)
        return QSize(
            option.rect.width(),
            _ROW_HEIGHT if row and row.selectable else _HEADER_HEIGHT,
        )

    @staticmethod
    def _badge_rects(
        row: PickerRow, rect: QRect, fm: QFontMetrics, left: int
    ) -> list[tuple[str, QRect]]:
        out: list[tuple[str, QRect]] = []
        x = left
        for badge in row.badges:
            text = row.status_text if badge == "status" else BADGE_LABELS[badge]
            width = fm.horizontalAdvance(text) + 10
            out.append((badge, QRect(x, rect.top() + 6, width, rect.height() - 12)))
            x += width + 4
        return out

    def _layout(self, row: PickerRow, rect: QRect, fm: QFontMetrics) -> dict[str, Any]:
        thumb = QRectF(
            rect.left() + 6, rect.center().y() - 9, _THUMB.width(), _THUMB.height()
        )
        name_x = int(thumb.right()) + 8
        col_x = rect.right() - 6
        columns = []
        for _title, width in reversed(_COLUMNS):
            columns.append(QRect(col_x - width, rect.top(), width, rect.height()))
            col_x -= width
        columns.reverse()
        ref = row.ref
        label = ref.label() if ref is not None else ""
        if ref is not None and ref.kind in (GlassKind.CATALOG, GlassKind.USER):
            label = ref.name
        name_w = fm.horizontalAdvance(label) + 4
        chip = None
        x = name_x + name_w + 4
        if row.ref and row.ref.catalog:
            cw = fm.horizontalAdvance(row.ref.catalog) + 10
            chip = QRect(x, rect.top() + 6, cw, rect.height() - 12)
            x += cw + 6
        badges = self._badge_rects(row, rect, fm, x)
        return {
            "thumb": thumb,
            "name": QRect(name_x, rect.top(), name_w, rect.height()),
            "label": label,
            "chip": chip,
            "badges": badges,
            "columns": columns,
        }

    def badge_at(
        self, index: QModelIndex, rect: QRect, pos: QPoint, fm: QFontMetrics
    ) -> str | None:
        """Return the badge id under ``pos`` in an item laid out in ``rect``."""
        row: PickerRow | None = index.data(_ROLE_ROW)
        if row is None or not row.selectable:
            return None
        for badge, brect in self._layout(row, rect, fm)["badges"]:
            if brect.contains(pos):
                return badge
        return None

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        row: PickerRow = index.data(_ROLE_ROW)
        rect = option.rect
        pal = option.palette
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        text_color = pal.color(pal.ColorRole.Text)
        muted = QColor(text_color)
        muted.setAlphaF(0.6)
        if not row.selectable:
            font = painter.font()
            font.setPointSizeF(max(font.pointSizeF() - 1.0, 7.0))
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(muted)
            painter.drawText(
                rect.adjusted(8, 0, 0, 0),
                Qt.AlignVCenter | Qt.AlignLeft,
                row.header.upper(),
            )
            painter.restore()
            return
        selected = bool(option.state & QStyle.State_Selected)
        hovered = index.row() == self.hover_row
        if selected:
            tint = QColor(pal.color(pal.ColorRole.Highlight))
            tint.setAlpha(70)
            painter.fillRect(rect, tint)
        elif hovered:
            tint = QColor(text_color)
            tint.setAlpha(18)
            painter.fillRect(rect, tint)
        fm = painter.fontMetrics()
        lay = self._layout(row, rect, fm)
        fade = 0.5 if row.dimmed else 1.0
        # nd-Vd thumbnail
        thumb: QRectF = lay["thumb"]
        frame = QColor(text_color)
        frame.setAlphaF(0.25 * fade + 0.1)
        painter.setPen(QPen(frame, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(thumb, 3, 3)
        ref = row.ref
        dot = _thumbnail_point(ref.nd, ref.vd, thumb)
        if dot is not None:
            hue = QColor(
                BADGE_COLORS["user" if ref.kind is GlassKind.USER else "model"][0]
            )
            if ref.kind in (GlassKind.CATALOG, GlassKind.IDEAL, GlassKind.AIR):
                hue = QColor(text_color)
            hue.setAlphaF(0.9 * fade)
            painter.setPen(Qt.NoPen)
            painter.setBrush(hue)
            painter.drawEllipse(dot, 3, 3)
        # name and catalog chip
        name_color = QColor(text_color)
        name_color.setAlphaF(fade)
        painter.setPen(name_color)
        bold = painter.font()
        bold.setBold(True)
        painter.setFont(bold)
        painter.drawText(lay["name"], Qt.AlignVCenter | Qt.AlignLeft, lay["label"])
        painter.setFont(option.font)
        small = painter.font()
        small.setPointSizeF(max(small.pointSizeF() - 1.5, 6.5))
        painter.setFont(small)
        chip: QRect | None = lay["chip"]
        if chip is not None:
            outline = QColor(text_color)
            outline.setAlphaF(0.35 * fade + 0.05)
            painter.setPen(QPen(outline, 1))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(chip, 4, 4)
            painter.setPen(muted)
            painter.drawText(chip, Qt.AlignCenter, ref.catalog)
        for badge, brect in lay["badges"]:
            fill, ink = BADGE_COLORS[badge]
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(fill))
            painter.drawRoundedRect(brect, 4, 4)
            painter.setPen(QColor(ink))
            text = row.status_text if badge == "status" else BADGE_LABELS[badge]
            painter.drawText(brect, Qt.AlignCenter, text)
        # numeric columns
        painter.setFont(option.font)
        values = (
            "—" if ref.nd is None else f"{ref.nd:.4f}",
            "—" if ref.vd is None else f"{ref.vd:.1f}",
            "—" if ref.dpgf is None else f"{ref.dpgf:+.4f}",
        )
        painter.setPen(name_color if not row.dimmed else muted)
        for col, text in zip(lay["columns"], values, strict=True):
            painter.drawText(col, Qt.AlignVCenter | Qt.AlignRight, text)
        painter.restore()


# ---------------------------------------------------------------------------
# Picker
# ---------------------------------------------------------------------------


class GlassPicker(QFrame):
    """Popover that ranks and previews glasses.

    The picker never takes keyboard focus; the host widget forwards keys to
    :meth:`handle_key`. Preview is optional: with ``set_preview_callback`` the
    picker calls ``callback(swaps, fidelity)`` where ``swaps`` is a tuple of
    ``(surface, GlassRef)`` and an empty tuple means "restore the original".
    Results come back through :meth:`receive_preview`.

    Signals:
        glassApplied: The user chose a glass (``GlassRef``).
        cancelled: The user pressed Esc; the original is restored.
        openInMaterials: The footer button was pressed (``GlassRef`` or None).
        closed: The popover was hidden.
    """

    glassApplied = Signal(object)
    cancelled = Signal()
    openInMaterials = Signal(object)
    closed = Signal()

    def __init__(
        self,
        index: GlassIndex | None = None,
        palette: Palette | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            parent, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus
        )
        self.setObjectName("GlassPicker")
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setFrameShape(QFrame.StyledPanel)
        self._index = index
        self._palette = palette
        self._band: tuple[float, float] | None = None
        self._preview_cb: Callable[[tuple, str], None] | None = None
        self._surface: int | None = None
        self._current: GlassRef | None = None
        self._legacy_bare = False
        self._index_provider: Callable[[], GlassIndex | None] | None = None
        self._query = ""
        self._name_filter: str | None = None
        self._catalog: str | None = None
        self._recent: list[GlassRef] = []
        self._cache: dict[str, str] = {}
        self._awaiting: str | None = None
        self.last_search_ms = 0.0

        self._model = _RowModel(self)
        self._delegate = _RowDelegate(self)
        self._view = QListView(self)
        self._view.setObjectName("GlassPickerList")
        self._view.setModel(self._model)
        self._view.setItemDelegate(self._delegate)
        self._view.setFocusPolicy(Qt.NoFocus)
        self._view.setMouseTracking(True)
        self._view.setUniformItemSizes(False)
        self._view.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._view.setFrameShape(QFrame.NoFrame)
        self._view.setSelectionMode(QListView.SingleSelection)
        self._view.viewport().installEventFilter(self)
        self._view.setMinimumWidth(480)
        self._view.setMinimumHeight(240)

        self._headline = QLabel("", self)
        self._headline.setObjectName("GlassPickerHeadline")
        self._headline.setFocusPolicy(Qt.NoFocus)
        self._filter_label = QLabel("", self)
        self._filter_label.setObjectName("GlassPickerFilter")
        self._open_button = QPushButton("Open in Materials", self)
        self._open_button.setObjectName("GlassPickerOpenButton")
        self._open_button.setFocusPolicy(Qt.NoFocus)
        self._open_button.clicked.connect(
            lambda: self.openInMaterials.emit(self.selected_ref() or self._current)
        )
        hint = QLabel("↑↓ move   Enter apply   Esc restore   Tab catalog", self)
        hint.setObjectName("GlassPickerHint")
        top = QHBoxLayout()
        top.addWidget(self._filter_label, 1)
        top.addWidget(self._headline, 0, Qt.AlignRight)
        bottom = QHBoxLayout()
        bottom.addWidget(hint, 1)
        bottom.addWidget(self._open_button, 0)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)
        lay.addLayout(top)
        lay.addWidget(self._view, 1)
        lay.addLayout(bottom)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(70)
        self._debounce.timeout.connect(self._fire_preview)
        self._view.selectionModel().currentChanged.connect(self._on_current_changed)

    # -- injection ------------------------------------------------------------

    def set_index(self, index: GlassIndex | None) -> None:
        """Set the glass index; rebuilds the list if visible."""
        self._index = index
        if self.isVisible():
            self._rebuild()

    def set_index_provider(
        self, provider: Callable[[], GlassIndex | None] | None
    ) -> None:
        """Set a callable asked for the index on first open (lazy loading)."""
        self._index_provider = provider

    def _current_ambiguous(self) -> bool:
        """Whether the current legacy bare name exists in several catalogs."""
        cur = self._current
        if not self._legacy_bare or cur is None or self._index is None:
            return False
        return self._index.is_ambiguous(cur.name)

    def set_palette(self, palette: Palette | None) -> None:
        """Set the palette used to rank and dim glasses."""
        self._palette = palette
        self._catalog = None
        if self.isVisible():
            self._rebuild()

    def set_system_band(self, band: tuple[float, float] | None) -> None:
        """Set the system wavelength band ``(min, max)`` in micrometres."""
        self._band = band

    def set_preview_callback(
        self, callback: Callable[[tuple, str], None] | None
    ) -> None:
        """Set ``callback(swaps, fidelity)`` used for live previews."""
        self._preview_cb = callback

    def set_recent(self, recent: list[GlassRef]) -> None:
        """Replace the recent list (most recent first)."""
        self._recent = list(recent)

    @property
    def recent(self) -> list[GlassRef]:
        """Recently applied glasses, most recent first."""
        return list(self._recent)

    # -- state ------------------------------------------------------------------

    @property
    def rows(self) -> list[PickerRow]:
        """The rows currently listed."""
        return self._model.rows

    @property
    def catalog_filter(self) -> str | None:
        """The catalog the list is restricted to, or None."""
        return self._catalog

    @property
    def name_filter(self) -> str | None:
        """The name listed across catalogs after a badge click, or None."""
        return self._name_filter

    @property
    def query(self) -> str:
        """The current query text."""
        return self._query

    def selected_ref(self) -> GlassRef | None:
        """Return the glass of the highlighted row, or None."""
        i = self._view.currentIndex().row()
        rows = self._model.rows
        return rows[i].ref if 0 <= i < len(rows) else None

    def selected_row(self) -> PickerRow | None:
        """Return the highlighted row, or None."""
        i = self._view.currentIndex().row()
        rows = self._model.rows
        return rows[i] if 0 <= i < len(rows) else None

    # -- opening ------------------------------------------------------------------

    def open_for(
        self,
        surface: int | None,
        current: GlassRef | None,
        anchor: QWidget | None = None,
        *,
        ambiguous: bool = False,
        query: str = "",
    ) -> None:
        """Show the picker for one surface.

        Args:
            surface: Surface index whose material is edited (None: no preview).
            current: The material now on the surface.
            anchor: Widget the popover is placed under.
            ambiguous: Whether ``current`` is a legacy bare name (the amber
                badge shows when the name exists in several catalogs).
            query: Initial query text.
        """
        self._surface = surface
        self._current = current
        self._legacy_bare = ambiguous
        if self._index is None and self._index_provider is not None:
            self.set_index(self._index_provider())
        self._name_filter = None
        self._catalog = None
        self._cache.clear()
        self._query = query
        self._rebuild()
        if anchor is not None:
            origin = anchor.mapToGlobal(QPoint(0, anchor.height() + 2))
            self.move(origin)
        self.adjustSize()
        self.show()
        self.raise_()

    def set_query(self, text: str) -> None:
        """Update the query and re-rank (keeps the picker open)."""
        self._query = text
        self._name_filter = None
        self._rebuild()

    def filter_name(self, name: str) -> None:
        """List glasses named ``name`` across catalogs (badge click)."""
        self._name_filter = name
        self._catalog = None
        self._rebuild()

    # -- building rows ----------------------------------------------------------------

    def _badges_for(
        self, hit: GlassHit | None, ref: GlassRef, ambiguous: bool = False
    ) -> tuple[tuple[str, ...], str]:
        badges: list[str] = []
        status_text = ""
        if ambiguous:
            badges.append("ambiguous")
        if ref.kind is GlassKind.MODEL:
            badges.append("model")
        if ref.kind is GlassKind.USER:
            badges.append("user")
        if ref.kind in (GlassKind.CATALOG, GlassKind.USER) and ref.nd is None:
            badges.append("no_nd")
        if hit is not None and self._band is not None:
            lo, hi = self._band
            if (hit.lambda_min is not None and hit.lambda_min > lo + 1e-9) or (
                hit.lambda_max is not None and hit.lambda_max < hi - 1e-9
            ):
                badges.append("out_of_range")
        if hit is not None and hit.status is not None and hit.status.status:
            badges.append("status")
            status_text = hit.status.status[:12]
        return tuple(badges), status_text

    def _row_for_hit(self, hit: GlassHit) -> PickerRow:
        badges, status_text = self._badges_for(hit, hit.ref)
        tip = hit.ref.label()
        if hit.status is not None and hit.status.relative_price is not None:
            tip += f"\nrelative price {hit.status.relative_price:g}"
        row = PickerRow(
            hit.ref, "", badges, status_text, not hit.in_palette, hit.tier, tooltip=tip
        )
        row.delta = self._cache.get(row.key)
        return row

    def _row_for_ref(self, ref: GlassRef, *, ambiguous: bool = False) -> PickerRow:
        badges, status_text = self._badges_for(None, ref, ambiguous)
        row = PickerRow(ref, "", badges, status_text)
        row.delta = self._cache.get(row.key)
        return row

    def _library_row(self, ref: GlassRef, in_palette: bool = True) -> PickerRow:
        """Row for a catalog glass, enriched from the index when possible."""
        if self._index is not None and ref.catalog:
            rows = self._index.lookup(ref.name, ref.catalog)
            if rows:
                hit = self._index.hit_at(rows[0], 0, in_palette)
                return self._row_for_hit(hit)
        return self._row_for_ref(ref)

    def _build_rows(self) -> list[PickerRow]:
        idx = self._index
        rows: list[PickerRow] = []
        if self._name_filter is not None:
            if idx is not None:
                for hit in idx.search(
                    self._name_filter,
                    palette=self._palette,
                    limit=RESULT_CAP,
                    exact_name=True,
                ):
                    rows.append(self._row_for_hit(hit))
            return rows
        parsed = parse_query(self._query)
        if parsed.kind == "empty":
            if self._current is not None:
                rows.append(PickerRow(header="Current"))
                rows.append(
                    self._row_for_ref(
                        self._current, ambiguous=self._current_ambiguous()
                    )
                )
            if idx is not None and self._current is not None:
                nd, vd = self._current.nd, self._current.vd
                if nd is not None and vd is not None:
                    near = idx.nearest(
                        nd,
                        vd,
                        k=SECTION_SIZE,
                        palette=self._palette,
                        exclude=(self._current.name, self._current.catalog),
                    )
                    if near:
                        rows.append(PickerRow(header="Nearest in palette"))
                        rows.extend(self._row_for_hit(h) for h in near)
            if self._recent:
                rows.append(PickerRow(header="Recent"))
                rows.extend(self._library_row(r) for r in self._recent[:SECTION_SIZE])
            return rows
        if parsed.ref is not None:
            rows.append(self._row_for_ref(parsed.ref))
        if parsed.kind in ("name", "air", "mirror") and idx is not None:
            for hit in idx.search(
                parsed.text,
                palette=self._palette,
                catalog=self._catalog,
                limit=RESULT_CAP,
            ):
                rows.append(self._row_for_hit(hit))
        return rows

    def _rebuild(self) -> None:
        import time

        start = time.perf_counter()
        rows = self._build_rows()
        self.last_search_ms = (time.perf_counter() - start) * 1000.0
        self._model.set_rows(rows)
        if self._name_filter is not None:
            self._filter_label.setText(f"All catalogs for {self._name_filter}")
        elif self._catalog:
            self._filter_label.setText(f"Catalog: {self._catalog}")
        else:
            self._filter_label.setText("All catalogs" if self._query.strip() else "")
        if self._index is None:
            self._filter_label.setText("Loading glass index…")
        self._headline.setText("")
        first = self._first_selectable(rows)
        if first >= 0:
            self._view.setCurrentIndex(self._model.index(first))

    @staticmethod
    def _first_selectable(rows: list[PickerRow]) -> int:
        for i, row in enumerate(rows):
            if row.selectable:
                return i
        return -1

    # -- keys -------------------------------------------------------------------------

    def move_selection(self, step: int) -> None:
        """Move the highlight by ``step`` selectable rows (wraps nowhere)."""
        rows = self._model.rows
        i = self._view.currentIndex().row()
        j = i
        while True:
            j += step
            if not 0 <= j < len(rows):
                return
            if rows[j].selectable:
                self._view.setCurrentIndex(self._model.index(j))
                self._view.scrollTo(self._model.index(j))
                return

    def cycle_catalog(self, step: int = 1) -> None:
        """Cycle the catalog filter: all, palette catalogs, then the others."""
        if self._index is None:
            return
        order = [None, *self._catalog_order()]
        pos = order.index(self._catalog) if self._catalog in order else 0
        self._catalog = order[(pos + step) % len(order)]
        self._name_filter = None
        self._rebuild()

    def _catalog_order(self) -> list[str]:
        keys = self._index.catalog_keys() if self._index is not None else []
        pal = self._palette
        if pal is None:
            return keys
        return sorted(keys, key=lambda c: (pal.catalog_rank(c), c))

    def handle_key(self, event: QKeyEvent) -> bool:
        """Handle a key forwarded from the host editor.

        Args:
            event: The key press.

        Returns:
            True when the picker consumed the key.
        """
        key = event.key()
        if key == Qt.Key_Down:
            self.move_selection(1)
        elif key == Qt.Key_Up:
            self.move_selection(-1)
        elif key in (Qt.Key_Return, Qt.Key_Enter):
            return self.apply_selected()
        elif key == Qt.Key_Escape:
            self.cancel()
        elif key == Qt.Key_Tab:
            self.cycle_catalog(1)
        elif key == Qt.Key_Backtab:
            self.cycle_catalog(-1)
        else:
            return False
        return True

    def apply_selected(self) -> bool:
        """Apply the highlighted glass.

        Returns:
            False when nothing applicable is highlighted.
        """
        ref = self.selected_ref()
        if ref is None:
            return False
        self._recent = [
            r for r in self._recent if r.key != ref.key or r.kind != ref.kind
        ]
        if ref.kind in (GlassKind.CATALOG, GlassKind.USER):
            self._recent.insert(0, ref)
            del self._recent[SECTION_SIZE * 2 :]
        self.hide()
        self.glassApplied.emit(ref)
        return True

    def cancel(self) -> None:
        """Restore the original material and close."""
        self.hide()
        self.cancelled.emit()

    def hideEvent(self, event: Any) -> None:  # noqa: N802
        super().hideEvent(event)
        self._debounce.stop()
        self._send_preview((), "coarse")
        self.closed.emit()

    # -- preview ----------------------------------------------------------------------

    def _on_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        row = self._model.rows[current.row()] if current.isValid() else None
        if row is None or row.ref is None:
            self._headline.setText("")
            return
        self._show_headline(row)
        self._debounce.start()

    def _show_headline(self, row: PickerRow) -> None:
        if self._preview_cb is None or self._surface is None:
            self._headline.setText("")
        elif row.delta is not None:
            self._headline.setText(row.delta)
        elif self._current is not None and row.key == self._key_of(self._current):
            self._headline.setText("current")
        else:
            self._headline.setText("Δ …")

    @staticmethod
    def _key_of(ref: GlassRef) -> str:
        return f"{ref.kind.value}:{ref.key}"

    def _preview_ref(self) -> GlassRef | None:
        row = self.selected_row()
        if row is None or row.ref is None:
            return None
        if row.ref.kind is GlassKind.MIRROR:
            return None
        return row.ref

    def _send_preview(self, swaps: tuple, fidelity: str) -> None:
        if self._preview_cb is not None and self._surface is not None:
            self._preview_cb(swaps, fidelity)

    def _fire_preview(self) -> None:
        ref = self._preview_ref()
        if ref is None or self._surface is None or self._preview_cb is None:
            return
        if self._current is not None and self._key_of(ref) == self._key_of(
            self._current
        ):
            self._send_preview((), "coarse")
            return
        self._awaiting = self._key_of(ref)
        self._send_preview(((self._surface, ref),), "coarse")

    @Slot(object)
    def receive_preview(self, result: PreviewResult) -> None:
        """Show the result of the latest preview request.

        Results that do not belong to the highlighted glass any more are
        cached for their row but not shown in the headline.

        Args:
            result: A ``PreviewResult``.
        """
        key = self._awaiting
        if key is None:
            return
        if getattr(result, "error", None):
            text = "Δ —"
        else:
            delta = result.headline_delta
            if math.isnan(delta):
                text = "Δ —"
            else:
                tail = " ~" if result.coarse else ""
                text = f"Δ {result.headline_name} {delta:+.4g}{tail}"
        self._cache[key] = text
        for i, row in enumerate(self._model.rows):
            if row.key == key:
                row.delta = text
                self._model.refresh_row(i)
        current = self.selected_row()
        if current is not None and current.key == key:
            self._headline.setText(text)

    # -- mouse ----------------------------------------------------------------------

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self._view.viewport():
            kind = event.type()
            if kind == QEvent.MouseMove:
                i = self._view.indexAt(event.position().toPoint()).row()
                if i != self._delegate.hover_row:
                    self._delegate.hover_row = i
                    self._view.viewport().update()
                    row = (
                        self._model.rows[i] if 0 <= i < len(self._model.rows) else None
                    )
                    if row is not None and row.selectable:
                        self._view.setCurrentIndex(self._model.index(i))
                return False
            if kind == QEvent.Leave:
                self._delegate.hover_row = -1
                self._view.viewport().update()
            if kind == QEvent.MouseButtonPress:
                pos = event.position().toPoint()
                index = self._view.indexAt(pos)
                if index.isValid():
                    badge = self._delegate.badge_at(
                        index,
                        self._view.visualRect(index),
                        pos,
                        self._view.fontMetrics(),
                    )
                    row = self._model.rows[index.row()]
                    if badge == "ambiguous" and row.ref is not None:
                        self.filter_name(row.ref.name)
                        return True
                    if row.selectable:
                        self._view.setCurrentIndex(index)
                        self.apply_selected()
                        return True
        return super().eventFilter(watched, event)

    def badge_rect(self, row_number: int, badge: str) -> QRect | None:
        """Return the viewport rectangle of a badge (tests, tooltips)."""
        index = self._model.index(row_number)
        row = self._model.rows[row_number]
        if row.ref is None:
            return None
        rect = self._view.visualRect(index)
        for name, brect in self._delegate._layout(row, rect, self._view.fontMetrics())[
            "badges"
        ]:
            if name == badge:
                return brect
        return None


# ---------------------------------------------------------------------------
# Host
# ---------------------------------------------------------------------------


class GlassPickerHost(QObject):
    """Attach a :class:`GlassPicker` to one ``QLineEdit``.

    The host opens the picker when the user types, presses F4 or Ctrl+Space,
    forwards navigation keys while it is visible, and hides it on focus loss.
    Plain typing and Enter still work when the picker is closed or has no
    highlighted glass.

    Args:
        edit: The line edit (a cell editor or an inspector field).
        picker: The shared picker.
        surface: Returns the surface index being edited.
        current: Returns ``(GlassRef or None, ambiguous)`` for the surface.
        apply: Called with the chosen ``GlassRef``.
    """

    def __init__(
        self,
        edit: QLineEdit,
        picker: GlassPicker,
        surface: Callable[[], int | None],
        current: Callable[[], tuple[GlassRef | None, bool]],
        apply: Callable[[GlassRef], None],
    ) -> None:
        super().__init__(edit)
        self.edit = edit
        self.picker = picker
        self._surface = surface
        self._current = current
        self._apply = apply
        self._connected = False
        edit.installEventFilter(self)
        edit.textEdited.connect(self._on_text_edited)

    def _ensure_connected(self) -> None:
        if not self._connected:
            self.picker.glassApplied.connect(self._on_applied)
            self.picker.cancelled.connect(self._on_cancelled)
            self._connected = True

    def _disconnect(self) -> None:
        if self._connected:
            for signal, slot in (
                (self.picker.glassApplied, self._on_applied),
                (self.picker.cancelled, self._on_cancelled),
            ):
                with contextlib.suppress(RuntimeError, TypeError):
                    signal.disconnect(slot)
            self._connected = False

    def open(self, query: str | None = None) -> None:
        """Open the picker under the edit."""
        self._ensure_connected()
        ref, ambiguous = self._current()
        self.picker.open_for(
            self._surface(),
            ref,
            self.edit,
            ambiguous=ambiguous,
            query=self.edit.text() if query is None else query,
        )

    def _on_text_edited(self, text: str) -> None:
        if self.picker.isVisible() and self._connected:
            self.picker.set_query(text)
        else:
            self.open(text)

    def _on_applied(self, ref: GlassRef) -> None:
        self._disconnect()
        self._apply(ref)

    def _on_cancelled(self) -> None:
        self._disconnect()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is not self.edit:
            return False
        kind = event.type()
        if kind == QEvent.KeyPress:
            key = event.key()
            ctrl_space = key == Qt.Key_Space and event.modifiers() & Qt.ControlModifier
            if key == Qt.Key_F4 or ctrl_space:
                self.open()
                return True
            if (
                self.picker.isVisible()
                and self._connected
                and self.picker.handle_key(event)
            ):
                return True
        elif kind in (QEvent.FocusOut, QEvent.Hide, QEvent.Close):
            if self.picker.isVisible() and self._connected:
                focus = QApplication.focusWidget()
                if focus is not self.edit:
                    self.picker.cancel()
        return False


def attach_glass_picker(
    edit: QLineEdit,
    picker: GlassPicker,
    surface: Callable[[], int | None],
    current: Callable[[], tuple[GlassRef | None, bool]],
    apply: Callable[[GlassRef], None],
) -> GlassPickerHost:
    """Create a :class:`GlassPickerHost` owned by ``edit``.

    Args:
        edit: The line edit to attach to.
        picker: The shared picker.
        surface: Returns the edited surface index.
        current: Returns ``(current GlassRef, legacy ambiguous flag)``.
        apply: Called with the chosen glass.

    Returns:
        The host (already attached).
    """
    return GlassPickerHost(edit, picker, surface, current, apply)


class SharedGlassIndex(QObject):
    """Process-wide lazy glass index, built once in a background thread.

    ``get()`` starts loading on first use and returns None until the index is
    ready; ``ready`` is then emitted on the GUI thread.

    Signals:
        ready: The finished ``GlassIndex``.
    """

    ready = Signal(object)
    _instance: SharedGlassIndex | None = None

    def __init__(self) -> None:
        super().__init__()
        from optiland_gui.services.material_library import GlassIndexLoader

        self.index: GlassIndex | None = None
        self._loader = GlassIndexLoader(self.ready.emit)
        self.ready.connect(self._store)

    @classmethod
    def instance(cls) -> SharedGlassIndex:
        """Return the shared instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _store(self, index: GlassIndex) -> None:
        self.index = index

    def get(self) -> GlassIndex | None:
        """Return the index if ready, else start loading and return None."""
        if self.index is None:
            self._loader.start()
        return self.index


def make_shared_picker(parent: QWidget | None = None) -> GlassPicker:
    """Create a picker fed by :class:`SharedGlassIndex` (lazy loading).

    Args:
        parent: Owner widget.

    Returns:
        The picker.
    """
    picker = GlassPicker(parent=parent)
    shared = SharedGlassIndex.instance()
    picker.set_index_provider(shared.get)
    shared.ready.connect(picker.set_index)
    return picker
