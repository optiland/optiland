"""Pair/triplet finder and Make real sections of the Materials workspace.

``FinderSection`` lets the user pick two or three glass elements, runs the
finder through :class:`MaterialsService`, lists the ranked candidates with a
power-split bar and applies one as a single undo entry. ``MakeRealBox`` lists
the nearest catalog glasses for a model-glass row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.glass_finder import apply_target_powers
from optiland_gui.services.materials_model import (
    FinderCandidate,
    FinderRequest,
    GlassKind,
    GlassRef,
    PreviewResult,
)
from optiland_gui.theme.engine import current_theme
from optiland_gui.utils.variants import set_variant

if TYPE_CHECKING:
    from optiland_gui.services.materials_service import MaterialsService

#: Sort keys of the result list: label -> key function of a result row.
SORT_MODES = ("Residual", "Power ratio", "Headline Δ")


def headline_delta(result: PreviewResult | None) -> float | None:
    """Return ``after - before`` of a preview headline, or None."""
    if result is None or result.error:
        return None
    return float(result.headline_after) - float(result.headline_before)


def sort_candidates(
    candidates: list[FinderCandidate], mode: str
) -> list[FinderCandidate]:
    """Return candidates ordered by a sort mode.

    Args:
        candidates: Finder results (any order).
        mode: One of ``SORT_MODES``. ``"Residual"`` is the spec default (pairs
            by ``|secondary residual|``, triplets by power ratio, then residual);
            ``"Power ratio"`` sorts by ``max|phi|/|Phi|``; ``"Headline Δ"``
            sorts by the traced headline change, candidates without a preview
            last.

    Returns:
        A new sorted list.
    """
    if mode == "Power ratio":
        return sorted(
            candidates,
            key=lambda c: (c.power_ratio_max, abs(c.secondary_residual)),
        )
    if mode == "Headline Δ":

        def key(c: FinderCandidate):
            delta = headline_delta(c.preview)
            return (delta is None, delta if delta is not None else 0.0)

        return sorted(candidates, key=key)
    if len(candidates) and len(candidates[0].refs) == 3:
        return sorted(
            candidates,
            key=lambda c: (c.power_ratio_max, abs(c.secondary_residual)),
        )
    return sorted(
        candidates, key=lambda c: (abs(c.secondary_residual), c.power_ratio_max)
    )


class PowerBar(QWidget):
    """Horizontal bar splitting the element powers by magnitude and sign."""

    def __init__(self, powers: tuple[float, ...], parent: QWidget | None = None):
        super().__init__(parent)
        self.powers = powers
        self.setMinimumSize(90, 14)
        self.setToolTip(" / ".join(f"{p * 1000:+.2f} /m" for p in powers))

    def paintEvent(self, _event) -> None:  # noqa: N802
        total = sum(abs(p) for p in self.powers) or 1.0
        painter = QPainter(self)
        engine = current_theme()
        positive, negative = engine.color("info"), engine.color("warning")
        x = 1.0
        width = self.width() - 2.0
        for p in self.powers:
            w = width * abs(p) / total
            painter.fillRect(
                int(x),
                2,
                max(int(w) - 1, 1),
                self.height() - 4,
                positive if p >= 0 else negative,
            )
            x += w


class FinderSection(QWidget):
    """Element selection, Run, ranked results, Apply and the Optimize link."""

    optimizeRequested = Signal()

    COLUMNS = ("Glasses", "Power split", "Residual", "Ratio", "Δ headline")

    def __init__(
        self, service: MaterialsService, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("FinderSection")
        self._service = service
        self._candidates: list[FinderCandidate] = []
        self._shown: list[FinderCandidate] = []
        self._surfaces: tuple[int, ...] = ()
        self._preview_row: int | None = None

        title = QLabel("Pair / triplet finder", self)
        title.setObjectName("GlassCardTitle")
        hint = QLabel("Elements (2 or 3):", self)
        hint.setObjectName("MaterialsNote")
        self.elements = QListWidget(self)
        self.elements.setMaximumHeight(96)
        self.run_button = QPushButton("Run", self)
        set_variant(self.run_button, "secondary")
        self.run_button.clicked.connect(self.run)
        self.sort_combo = QComboBox(self)
        self.sort_combo.addItems(SORT_MODES)
        self.sort_combo.currentTextChanged.connect(lambda _t: self._populate())
        self.status = QLabel("", self)
        self.status.setObjectName("MaterialsNote")
        self.status.setWordWrap(True)
        self.table = QTableWidget(0, len(self.COLUMNS), self)
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(120)
        self.table.itemSelectionChanged.connect(self._on_selected)
        self.apply_button = QPushButton("Apply", self)
        set_variant(self.apply_button, "primary")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.apply_selected)
        self.optimize_button = QPushButton("Optimize…", self)
        self.optimize_button.setFlat(True)
        set_variant(self.optimize_button, "ghost")
        self.optimize_button.setToolTip("Open the Optimization workspace.")
        self.optimize_button.clicked.connect(self.optimizeRequested)

        top = QHBoxLayout()
        top.addWidget(self.run_button)
        top.addWidget(QLabel("Sort", self))
        top.addWidget(self.sort_combo, 1)
        bottom = QHBoxLayout()
        bottom.addWidget(self.apply_button)
        bottom.addWidget(self.optimize_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        for item in (title, hint, self.elements):
            layout.addWidget(item)
        layout.addLayout(top)
        layout.addWidget(self.status)
        layout.addWidget(self.table, 1)
        layout.addLayout(bottom)

        service.rowsChanged.connect(self._fill_elements)
        service.focusChanged.connect(self._select_defaults)
        service.finderReady.connect(self.set_candidates)
        service.busyChanged.connect(self._on_busy)
        service.previewReady.connect(self._on_preview)
        self.elements.itemChanged.connect(lambda _i: self._update_run())
        self._fill_elements()

    # -- elements -------------------------------------------------------

    def _substitutable(self) -> list:
        return [r for r in self._service.rows() if r.substitutable]

    def _fill_elements(self, *_args) -> None:
        checked = set(self.selected_surfaces())
        rows = self._substitutable()
        self.elements.blockSignals(True)
        self.elements.clear()
        for row in rows:
            item = QListWidgetItem(f"S{row.surface}  {row.ref.label()}")
            item.setData(Qt.ItemDataRole.UserRole, row.surface)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked
                if row.surface in checked
                else Qt.CheckState.Unchecked
            )
            self.elements.addItem(item)
        self.elements.blockSignals(False)
        if not checked:
            self._select_defaults()
        self._update_run()

    def _select_defaults(self, *_args) -> None:
        """Check the focused element and its nearest neighbours (up to 3)."""
        focus = self._service.focused_surface()
        surfaces = [r.surface for r in self._substitutable()]
        if focus is None or not surfaces:
            return
        near = sorted(surfaces, key=lambda s: (abs(s - focus), s))
        if focus not in surfaces:
            near = near[:3]
        chosen = set(near[:3])
        self.elements.blockSignals(True)
        for i in range(self.elements.count()):
            item = self.elements.item(i)
            on = item.data(Qt.ItemDataRole.UserRole) in chosen
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self.elements.blockSignals(False)
        self._update_run()

    def selected_surfaces(self) -> tuple[int, ...]:
        """Return the checked element surfaces, in surface order."""
        return tuple(
            int(self.elements.item(i).data(Qt.ItemDataRole.UserRole))
            for i in range(self.elements.count())
            if self.elements.item(i).checkState() == Qt.CheckState.Checked
        )

    def _update_run(self) -> None:
        count = len(self.selected_surfaces())
        self.run_button.setEnabled(count in (2, 3))
        if count not in (2, 3):
            self.status.setText("Select two or three elements.")
        elif self.status.text() == "Select two or three elements.":
            self.status.setText("")

    def find_partners(self) -> None:
        """Select the focused element with its neighbours and run."""
        self._select_defaults()
        if self.run_button.isEnabled():
            self.run()

    # -- run ------------------------------------------------------------

    def run(self) -> None:
        """Run the finder for the checked elements."""
        surfaces = self.selected_surfaces()
        if len(surfaces) not in (2, 3):
            return
        self._surfaces = surfaces
        self.status.setText("Searching…")
        self._service.run_finder(
            FinderRequest(surfaces, 0, self._service.palette(), 20)
        )

    def _on_busy(self, busy: bool) -> None:
        self.run_button.setEnabled(not busy and len(self.selected_surfaces()) in (2, 3))

    def set_candidates(self, candidates: list[FinderCandidate]) -> None:
        """Show finder results (slot of ``finderReady``)."""
        self._candidates = list(candidates)
        error = getattr(self._service, "finder_error", "")
        if candidates:
            self.status.setText(f"{len(candidates)} candidates")
        else:
            self.status.setText(error or "No combination found for this palette.")
        self._populate()

    def _populate(self) -> None:
        self._shown = sort_candidates(self._candidates, self.sort_combo.currentText())
        self.table.setRowCount(len(self._shown))
        for r, c in enumerate(self._shown):
            names = " + ".join(ref.name for ref in c.refs)
            delta = headline_delta(c.preview)
            cells = (
                names,
                "",
                f"{c.secondary_residual:+.2e}",
                f"{c.power_ratio_max:.2f}",
                "—" if delta is None else f"{delta:+.3g}",
            )
            for col, text in enumerate(cells):
                self.table.setItem(r, col, QTableWidgetItem(text))
            self.table.setCellWidget(r, 1, PowerBar(c.powers))
        self.apply_button.setEnabled(False)

    # -- selection, preview, apply -------------------------------------

    def selected_candidate(self) -> FinderCandidate | None:
        """Return the highlighted candidate, if any."""
        rows = self.table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self._shown):
            return None
        return self._shown[rows[0].row()]

    def _on_selected(self) -> None:
        candidate = self.selected_candidate()
        self.apply_button.setEnabled(candidate is not None)
        if candidate is None:
            return
        self._preview_row = self.table.selectionModel().selectedRows()[0].row()
        try:
            self._service.request_preview(
                list(zip(self._surfaces, candidate.refs, strict=True)),
                fidelity="full",
                powers=list(apply_target_powers(candidate, self._surfaces)),
            )
        except NotImplementedError:
            self._preview_row = None

    def _on_preview(self, result: PreviewResult) -> None:
        row = self._preview_row
        if row is None or row >= len(self._shown):
            return
        self._shown[row].preview = result
        delta = headline_delta(result)
        self.table.item(row, 4).setText("—" if delta is None else f"{delta:+.3g}")

    def apply_selected(self) -> None:
        """Apply the highlighted candidate as one undo entry."""
        candidate = self.selected_candidate()
        if candidate is None:
            return
        swaps = list(zip(self._surfaces, candidate.refs, strict=True))
        powers = list(apply_target_powers(candidate, self._surfaces))
        try:
            self._service.apply(swaps, powers=powers)
        except (NotImplementedError, ValueError) as exc:
            self.status.setText(str(exc))
            return
        self.status.setText("Applied. Run Optimize to refine the design.")


class MakeRealBox(QWidget):
    """Nearest catalog glasses for the focused model-glass row."""

    def __init__(
        self, service: MaterialsService, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("MakeRealBox")
        self._service = service
        self._refs: list[GlassRef] = []
        title = QLabel("Make real", self)
        title.setObjectName("GlassCardTitle")
        self.list = QListWidget(self)
        self.list.setMaximumHeight(120)
        self.preview_button = QPushButton("Preview", self)
        self.apply_button = QPushButton("Apply", self)
        set_variant(self.preview_button, "secondary")
        set_variant(self.apply_button, "secondary")
        self.message = QLabel("", self)
        self.message.setObjectName("MaterialsNote")
        self.message.setWordWrap(True)
        self.preview_button.clicked.connect(self.preview_selected)
        self.apply_button.clicked.connect(self.apply_selected)
        buttons = QHBoxLayout()
        buttons.addWidget(self.preview_button)
        buttons.addWidget(self.apply_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(title)
        layout.addWidget(self.list)
        layout.addLayout(buttons)
        layout.addWidget(self.message)
        service.focusChanged.connect(self.refresh)
        service.rowsChanged.connect(self.refresh)
        service.paletteChanged.connect(self.refresh)
        self.refresh()

    def refresh(self, *_args) -> None:
        """List the nearest glasses when a model glass is focused."""
        focus = self._service.focused_surface()
        row = next((r for r in self._service.rows() if r.surface == focus), None)
        self._refs = []
        self.list.clear()
        visible = row is not None and row.ref.kind is GlassKind.MODEL
        if visible:
            try:
                self._refs = self._service.make_real(focus)
            except ValueError as exc:
                self.message.setText(str(exc))
            for ref in self._refs:
                self.list.addItem(
                    f"{ref.name} ({ref.catalog})  nd {ref.nd:.4f}  Vd {ref.vd:.1f}"
                )
            if self._refs:
                self.list.setCurrentRow(0)
        self.setVisible(visible)

    def _selected(self) -> tuple[int, GlassRef] | None:
        focus = self._service.focused_surface()
        index = self.list.currentRow()
        if focus is None or not 0 <= index < len(self._refs):
            return None
        return focus, self._refs[index]

    def preview_selected(self) -> None:
        """Request a preview of the highlighted glass."""
        picked = self._selected()
        if picked is None:
            return
        try:
            self._service.request_preview([picked], fidelity="full")
        except NotImplementedError as exc:
            self.message.setText(str(exc))

    def apply_selected(self) -> None:
        """Replace the model glass by the highlighted catalog glass."""
        picked = self._selected()
        if picked is None:
            return
        try:
            self._service.apply([picked])
        except (NotImplementedError, ValueError) as exc:
            self.message.setText(str(exc))
        else:
            self.message.setText("")
