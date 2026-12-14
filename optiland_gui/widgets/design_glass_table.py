"""The "Glasses in Design" table of the Materials workspace.

One row per surface of the active configuration. Mirrors, air and ideal
indices are muted and hidden unless "Show non-glass rows" is ticked. Badges
use their own hues (amber warns, red is invalid, violet is a user glass, teal
a model glass), never the selection blue, and are painted by a delegate so
they stay legible on selected and alternate rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.materials_model import (
    SUBSTITUTABLE_KINDS,
    DesignGlassRow,
    GlassKind,
    RowFlag,
)

if TYPE_CHECKING:
    from optiland_gui.services.materials_service import MaterialsService

#: Badge hues (never the selection blue).
HUES = {
    "amber": "#E0A030",
    "red": "#D9534F",
    "violet": "#9B7FD1",
    "teal": "#2BB3A3",
}
COLUMNS = ("S", "Glass", "nd", "Vd", "ΔPgF", "f (mm)", "Badges", "Vary")
BADGE_ROLE = Qt.ItemDataRole.UserRole + 1


def row_badges(row: DesignGlassRow) -> list[tuple[str, str, str]]:
    """Return ``(text, hue, tooltip)`` badges of a row, most important first."""
    flags, kind = row.flags, row.ref.kind
    badges = []
    if flags & RowFlag.AMBIGUOUS:
        badges.append(
            ("ambiguous", "amber", "Bare name exists in several catalogs; fix it.")
        )
    if flags & RowFlag.OUT_OF_RANGE:
        badges.append(
            ("range", "red", "Glass data does not cover all system wavelengths.")
        )
    if flags & RowFlag.NO_ND:
        badges.append(("no nd", "red", "The catalog has no refractive index."))
    if flags & RowFlag.CONFIG_VARIES:
        badges.append(("config", "amber", "Material varies between configurations."))
    if flags & RowFlag.SOLVE_LOCKED:
        badges.append(("solve", "amber", "Curvature is driven by a solve or pickup."))
    if flags & RowFlag.VARIABLE:
        badges.append(("vary", "teal", "Glass is an optimization variable."))
    if kind is GlassKind.USER:
        badges.append(("user", "violet", "User catalog glass."))
    if kind is GlassKind.MODEL:
        badges.append(("model", "teal", "Model glass (nd, Vd, ΔPgF)."))
    return badges


class _BadgeDelegate(QStyledItemDelegate):
    """Paints the badge pills of a row in fixed hues."""

    def paint(self, painter: QPainter, option, index) -> None:
        super().paint(painter, option, index)
        badges = index.data(BADGE_ROLE) or []
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        metrics = QFontMetrics(option.font)
        x = option.rect.left() + 4
        for text, hue, _tip in badges:
            width = metrics.horizontalAdvance(text) + 10
            pill = QRect(x, option.rect.center().y() - 8, width, 16)
            if pill.right() > option.rect.right():
                break
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(HUES[hue]))
            painter.drawRoundedRect(pill, 8, 8)
            painter.setPen(QColor("#101010"))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)
            x += width + 4
        painter.restore()

    def sizeHint(self, option, index) -> QSize:
        return QSize(96, 22)


class DesignGlassTable(QWidget):
    """Glass rows of the design, synced with the shared surface selection.

    Signals:
        pickerRequested: Surface to open the picker for (-1 for none).
    """

    pickerRequested = Signal(int)
    badgeClicked = Signal(int, str, str)

    def __init__(
        self, service: MaterialsService, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("DesignGlassTable")
        self._service = service
        self._rows: list[DesignGlassRow] = []
        self._updating = False
        self.table = QTableWidget(0, len(COLUMNS), self)
        self.table.setObjectName("DesignGlassGrid")
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setItemDelegateForColumn(6, _BadgeDelegate(self.table))
        header = self.table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(24)
        # Fixed widths from the font, so S, Glass, nd and Vd fit a narrow dock
        # and the rest scrolls; the glass name elides instead of shrinking them.
        metrics = self.table.fontMetrics()
        widths = {
            0: metrics.horizontalAdvance("S0") + 22,
            1: 104,
            2: metrics.horizontalAdvance("1.00000") + 26,
            3: metrics.horizontalAdvance("00.00") + 26,
            4: metrics.horizontalAdvance("+0.0000") + 26,
            5: metrics.horizontalAdvance("0000.0") + 26,
            6: 96,
            7: metrics.horizontalAdvance("substitute") + 14,
        }
        for column, width in widths.items():
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(column, width)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        self.show_all = QCheckBox("Show non-glass rows", self)
        self.empty = QWidget(self)
        self.empty.setObjectName("DesignGlassEmpty")
        empty_layout = QVBoxLayout(self.empty)
        text = QLabel(
            "No glass in this design yet. Pick a glass for a surface to see it here."
        )
        text.setWordWrap(True)
        button = QPushButton("Open picker")
        button.clicked.connect(lambda: self.pickerRequested.emit(-1))
        empty_layout.addWidget(text)
        empty_layout.addWidget(button)
        empty_layout.addStretch(1)
        self.note = QLabel("", self)
        self.note.setObjectName("MaterialsNote")
        self.note.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.show_all)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.empty, 1)
        layout.addWidget(self.note)
        self.show_all.toggled.connect(lambda _: self.set_rows(self._rows))
        self.table.itemSelectionChanged.connect(self._on_selection)
        self.table.cellClicked.connect(self._on_cell_clicked)
        service.rowsChanged.connect(self.set_rows)
        service.focusChanged.connect(self._on_focus)
        self.set_rows(service.rows())
        self._on_focus(service.focused_surface())

    # -- content --------------------------------------------------------

    def set_rows(self, rows: list[DesignGlassRow]) -> None:
        """Show rows (non-glass ones only when ticked)."""
        self._rows = list(rows)
        shown = [
            r
            for r in rows
            if self.show_all.isChecked() or r.ref.kind in SUBSTITUTABLE_KINDS
        ]
        has_glass = any(r.ref.kind in SUBSTITUTABLE_KINDS for r in rows)
        show_table = has_glass or self.show_all.isChecked()
        self.table.setVisible(show_table)
        self.empty.setVisible(not show_table)
        self._updating = True
        try:
            self.table.setRowCount(len(shown))
            for i, row in enumerate(shown):
                self._fill(i, row)
        finally:
            self._updating = False
        self._on_focus(self._service.focused_surface())

    def _fill(self, i: int, row: DesignGlassRow) -> None:
        ref = row.ref
        glass = ref.label() if ref.kind in SUBSTITUTABLE_KINDS else ref.name
        f_mm = f"{1.0 / row.power:.1f}" if row.power else "—"
        values = (
            f"S{row.surface}",
            glass,
            "—" if ref.nd is None else f"{ref.nd:.4f}",
            "—" if ref.vd is None else f"{ref.vd:.2f}",
            "—" if ref.dpgf is None else f"{ref.dpgf:+.4f}",
            f_mm,
            "",
            row.vary if row.vary != "off" else "",
        )
        muted = ref.kind not in SUBSTITUTABLE_KINDS
        for column, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, row.surface)
            if column == 1:
                item.setToolTip(ref.label())
            if muted:
                item.setForeground(QBrush(QColor("#8D969F")))
            if column >= 2 and column <= 5:
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            if column == 6:
                badges = row_badges(row)
                item.setData(BADGE_ROLE, badges)
                item.setToolTip("\n".join(f"{t}: {tip}" for t, _h, tip in badges))
            self.table.setItem(i, column, item)

    def surface_at(self, row: int) -> int | None:
        """Return the surface index of a table row."""
        item = self.table.item(row, 0)
        return None if item is None else int(item.data(Qt.ItemDataRole.UserRole))

    # -- selection ------------------------------------------------------

    def _on_selection(self) -> None:
        if self._updating:
            return
        rows = self.table.selectionModel().selectedRows()
        surface = self.surface_at(rows[0].row()) if rows else None
        self._service.focus_surface(surface)

    def _on_focus(self, surface) -> None:
        self._updating = True
        try:
            self.table.clearSelection()
            for i in range(self.table.rowCount()):
                if surface is not None and self.surface_at(i) == surface:
                    self.table.selectRow(i)
        finally:
            self._updating = False

    def _on_cell_clicked(self, row: int, column: int) -> None:
        """Emit ``badgeClicked(surface, glass name, badge)`` for a badge click."""
        if column != 6:
            return
        surface = self.surface_at(row)
        item = self.table.item(row, 6)
        badges = item.data(BADGE_ROLE) if item is not None else None
        if surface is None or not badges:
            return
        name = next((r.ref.name for r in self._rows if r.surface == surface), "")
        self.badgeClicked.emit(surface, name, badges[0][0])

    def _menu(self, pos) -> None:
        item = self.table.itemAt(pos)
        if item is None:
            return
        surface = int(item.data(Qt.ItemDataRole.UserRole))
        menu = QMenu(self)
        menu.addAction("Open picker", lambda: self.pickerRequested.emit(surface))
        vary = menu.addMenu("Vary")
        for mode in ("off", "model", "substitute"):
            vary.addAction(mode.capitalize(), lambda m=mode: self._vary(surface, m))
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _vary(self, surface: int, mode: str) -> None:
        try:
            self._service.set_vary(surface, mode)
        except NotImplementedError as exc:
            self.note.setText(str(exc))
