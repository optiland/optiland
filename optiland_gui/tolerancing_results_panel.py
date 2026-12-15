"""Results dock of the Tolerancing workspace: sensitivity, Monte Carlo, trials."""

from __future__ import annotations

import csv
import math
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QSortFilterProxyModel,
    Qt,
    QTimer,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.tolerancing_service import meets, wilson_interval
from optiland_gui.services.tolerancing_units import family_of, to_display, unit_for
from optiland_gui.widgets.cdf_chart import CdfChart
from optiland_gui.widgets.mc_histogram import McHistogram
from optiland_gui.widgets.tornado_chart import TornadoChart, TornadoItem
from optiland_gui.widgets.yield_chip import YieldChip, yield_text

if TYPE_CHECKING:
    from collections.abc import Iterable

    from optiland_gui.services.tolerancing_service import (
        MonteCarloData,
        SensitivityData,
        TolerancingService,
    )

#: Tolerances shown in the tornado chart unless "Show all" is checked.
TOP_TOLERANCES = 20
#: Redraw interval while Monte Carlo rows stream in.
REDRAW_MS = 100
_SENSITIVITY_TAB, _MONTE_CARLO_TAB, _TRIALS_TAB = range(3)


def _compensator_header(compensator: dict) -> str:
    label = compensator["label"]
    if compensator["key"] == "quick_focus" or "thickness" in label.lower():
        return f"{label} [mm]"
    return label


class TrialsModel(QAbstractTableModel):
    """Table of Monte Carlo trials over the service's record list.

    ``passed`` is a list that grows with the judged records; ``append`` shows
    the new ones.

    Args:
        parent: Qt parent.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.records: list[dict] = []
        self.criteria: list[dict] = []
        self.compensators: list[dict] = []
        self.passed: list[bool] = []
        self._count = 0

    def set_data(
        self,
        records: list[dict],
        criteria: list[dict],
        compensators: list[dict],
        passed: list[bool],
    ) -> None:
        """Show another run, or the same one with other limits.

        Args:
            records: Trial records.
            criteria: Criterion descriptions of the run.
            compensators: Compensator descriptions of the run.
            passed: Verdict per shown record.
        """
        self.beginResetModel()
        self.records, self.passed = records, passed
        self.criteria, self.compensators = criteria, compensators
        self._count = len(passed)
        self.endResetModel()

    def append(self) -> None:
        """Show the records that ``passed`` has grown by."""
        count = len(self.passed)
        if count > self._count:
            self.beginInsertRows(QModelIndex(), self._count, count - 1)
            self._count = count
            self.endInsertRows()

    def rowCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802
        """Return the number of trials."""
        return 0 if parent is not None and parent.isValid() else self._count

    def columnCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802
        """Return the number of columns."""
        if parent is not None and parent.isValid():
            return 0
        return 2 + len(self.criteria) + len(self.compensators)

    def headerData(  # noqa: N802
        self, section: int, orientation: Any, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        """Return the column titles."""
        if (
            orientation != Qt.Orientation.Horizontal
            or role != Qt.ItemDataRole.DisplayRole
        ):
            return None
        titles = ["Trial", "Result"]
        titles += [c["label"] for c in self.criteria]
        titles += [_compensator_header(c) for c in self.compensators]
        return titles[section]

    def value(self, row: int, column: int) -> Any:
        """Return the raw value of a cell."""
        record = self.records[row]
        if column == 0:
            return record["index"]
        if column == 1:
            if record["failed"]:
                return "failed"
            return "pass" if self.passed[row] else "fail"
        column -= 2
        if column < len(self.criteria):
            return record["criteria"].get(self.criteria[column]["uid"], math.nan)
        key = self.compensators[column - len(self.criteria)]["key"]
        return record["compensators"].get(key, math.nan)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        """Return the display or sort value of a cell."""
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            value = self.value(index.row(), index.column())
            return f"{value:.6g}" if isinstance(value, float) else str(value)
        if role == Qt.ItemDataRole.UserRole:
            value = self.value(index.row(), index.column())
            if isinstance(value, float) and math.isnan(value):
                return math.inf
            return value
        return None


class _TrialsFilter(QSortFilterProxyModel):
    """Restricts trials to one histogram bin, or to the failed ones."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSortRole(Qt.ItemDataRole.UserRole)
        self.bin: tuple[str, float, float] | None = None
        self.failed_only = False

    def set_filter(
        self, bin_: tuple[str, float, float] | None, failed_only: bool = False
    ) -> None:
        self.bin, self.failed_only = bin_, failed_only
        self.invalidateFilter()

    def filterAcceptsRow(self, row: int, parent: QModelIndex) -> bool:  # noqa: N802
        record = self.sourceModel().records[row]
        if self.failed_only:
            return record["failed"]
        if self.bin is None:
            return True
        key, low, high = self.bin
        return not record["failed"] and low <= record["criteria"][key] < high


class TolerancingResultsPanel(QWidget):
    """Shows the service's last results.

    Args:
        service: The tolerancing service.
        parent: Parent widget.
    """

    def __init__(
        self, service: TolerancingService, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("TolerancingResultsPanel")
        self.service = service
        self._theme = "dark"
        self._seen = 0
        self._passes: dict[str, int] = {}
        self._history: list[float] = []
        self._passed: list[bool] = []
        self._picked: str | None = None
        self._build_ui()

        self._redraw = QTimer(self)
        self._redraw.setSingleShot(True)
        self._redraw.setInterval(REDRAW_MS)
        self._redraw.timeout.connect(self._consume_trials)

        service.setupChanged.connect(self.refresh)
        service.criterionSelected.connect(self.refresh)
        service.sensitivityReady.connect(self.refresh)
        service.mcRowsAppended.connect(self._on_rows)
        service.mcFinished.connect(self.refresh)
        service.staleChanged.connect(self._update_header)
        service.stateChanged.connect(self._update_header)
        service.exportRequested.connect(self._export_dialog)
        for name, slot in (
            # staleness is per result; the aggregate signal can miss a flip
            ("documentCommitted", self._update_header),
            ("runStarted", self._show_run_tab),
        ):
            signal = getattr(service, name, None)
            if signal is not None:
                signal.connect(slot)
        self.refresh()

    # -- construction ---------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        header = QHBoxLayout()
        header.addWidget(QLabel("Criterion"))
        self.criterion_box = QComboBox()
        self.criterion_box.activated.connect(self._criterion_chosen)
        header.addWidget(self.criterion_box, 1)
        self.info_label = QLabel()
        self.info_label.setObjectName("TolResultsInfo")
        header.addWidget(self.info_label)
        self.heat_button = QPushButton("Heat")
        self.heat_button.setObjectName("TolHeatButton")
        self.heat_button.setCheckable(True)
        self.heat_button.setToolTip("Show tolerance heat on the lens editor")
        self.heat_button.hide()
        header.addWidget(self.heat_button)
        self.export_button = QPushButton("Export CSV")
        self.export_button.clicked.connect(self._export_dialog)
        header.addWidget(self.export_button)
        layout.addLayout(header)

        self.stale_banner = QFrame()
        self.stale_banner.setObjectName("TolStaleBanner")
        banner = QHBoxLayout(self.stale_banner)
        banner.setContentsMargins(8, 2, 4, 2)
        banner.addWidget(QLabel("Lens or setup changed since this run."), 1)
        self.rerun_button = QPushButton("Re-run")
        self.rerun_button.clicked.connect(self._rerun)
        banner.addWidget(self.rerun_button)
        layout.addWidget(self.stale_banner)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._sensitivity_tab(), "Sensitivity")
        self.tabs.addTab(self._monte_carlo_tab(), "Monte Carlo")
        self.tabs.addTab(self._trials_tab(), "Trials")
        self.tabs.currentChanged.connect(self._update_header)
        layout.addWidget(self.tabs, 1)

    def _sensitivity_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        top = QHBoxLayout()
        self.rss_label = QLabel()
        self.rss_label.setObjectName("TolHeadline")
        self.rss_label.setWordWrap(True)
        top.addWidget(self.rss_label, 1)
        self.show_all = QCheckBox("Show all")
        self.show_all.toggled.connect(self._fill_sensitivity)
        top.addWidget(self.show_all)
        layout.addLayout(top)

        split = QSplitter(Qt.Orientation.Horizontal)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.tornado = TornadoChart()
        self.tornado.barClicked.connect(self._bar_clicked)
        scroll.setWidget(self.tornado)
        # setWidget turns the fill on; the chart sits on the dock background.
        self.tornado.setAutoFillBackground(False)
        scroll.viewport().setAutoFillBackground(False)
        split.addWidget(scroll)
        self.rss_table = QTableWidget(0, 2)
        self.rss_table.setObjectName("TolRssTable")
        self.rss_table.setHorizontalHeaderLabels(["Tolerance", "RSS %"])
        self.rss_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.rss_table.verticalHeader().hide()
        header = self.rss_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.rss_table.setMinimumWidth(230)
        self.rss_table.cellClicked.connect(self._select_from_table)
        split.addWidget(self.rss_table)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)
        self.inspect_bar_button = QPushButton("Inspect tolerance")
        self.inspect_bar_button.setToolTip(
            "Show the lens at the worse limit of the clicked tolerance"
        )
        self.inspect_bar_button.setEnabled(False)
        self.inspect_bar_button.clicked.connect(self.inspect_tolerance)
        layout.addWidget(self.inspect_bar_button, 0, Qt.AlignmentFlag.AlignRight)
        return page

    def _monte_carlo_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.yield_chip = YieldChip()
        layout.addWidget(self.yield_chip)
        self.criteria_yield_label = QLabel()
        self.criteria_yield_label.setWordWrap(True)
        layout.addWidget(self.criteria_yield_label)
        self.failed_label = QLabel()
        self.failed_label.setObjectName("TolFailedNote")
        self.failed_label.setWordWrap(True)
        layout.addWidget(self.failed_label)

        self.mc_tabs = QTabWidget()
        charts = QSplitter(Qt.Orientation.Vertical)
        self.histogram = McHistogram()
        self.histogram.binClicked.connect(self._filter_bin)
        self.histogram.failedClicked.connect(self._filter_failed)
        self.cdf = CdfChart()
        charts.addWidget(self.histogram)
        charts.addWidget(self.cdf)
        self.mc_tabs.addTab(charts, "Criterion")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QWidget()
        self._compensator_layout = QVBoxLayout(holder)
        scroll.setWidget(holder)
        self.compensator_histograms: dict[str, McHistogram] = {}
        self.mc_tabs.addTab(scroll, "Compensators")
        layout.addWidget(self.mc_tabs, 1)
        return page

    def _trials_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        top = QHBoxLayout()
        self.filter_label = QLabel()
        top.addWidget(self.filter_label, 1)
        self.clear_filter_button = QPushButton("Clear filter")
        self.clear_filter_button.clicked.connect(self._clear_filter)
        top.addWidget(self.clear_filter_button)
        self.inspect_button = QPushButton("Inspect")
        self.inspect_button.clicked.connect(self.inspect_selected)
        top.addWidget(self.inspect_button)
        layout.addLayout(top)

        self.trials_model = TrialsModel(self)
        self.trials_filter = _TrialsFilter(self)
        self.trials_filter.setSourceModel(self.trials_model)
        self.trials_view = QTableView()
        self.trials_view.setModel(self.trials_filter)
        self.trials_view.setSortingEnabled(True)
        self.trials_view.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.trials_view.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.trials_view.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.trials_view.setAlternatingRowColors(True)
        self.trials_view.verticalHeader().hide()
        self.trials_view.selectionModel().selectionChanged.connect(self._update_buttons)
        layout.addWidget(self.trials_view, 1)
        self.clear_filter_button.hide()
        return page

    def set_heat(self, heat: Any) -> None:
        """Let the header button switch the tolerance heat.

        Args:
            heat: The ``ToleranceHeat`` of the lens views.
        """
        button = self.heat_button
        button.setChecked(heat.enabled)
        button.toggled.connect(heat.set_enabled)
        heat.changed.connect(lambda: button.setChecked(heat.enabled))
        button.show()

    # -- theme ----------------------------------------------------------

    def set_theme(self, theme: str) -> None:
        """Switch the charts between ``"dark"`` and ``"light"`` colors."""
        self._theme = theme
        for chart in (
            self.tornado,
            self.histogram,
            self.cdf,
            self.yield_chip,
            *self.compensator_histograms.values(),
        ):
            chart.set_theme(theme)

    def update_theme(self, theme: str) -> None:
        """Alias of ``set_theme``."""
        self.set_theme(theme)

    # -- refresh --------------------------------------------------------

    def refresh(self, *_args: Any) -> None:
        """Redraw everything from the service."""
        self._fill_criteria()
        self._fill_sensitivity()
        self._reset_trials()
        self._update_header()

    def _criteria_by_uid(self) -> dict:
        return {c.uid: c for c in self.service.setup.criteria}

    def _fill_criteria(self) -> None:
        box = self.criterion_box
        box.clear()
        for criterion in self.service.setup.criteria:
            if criterion.enabled:
                box.addItem(criterion.label or criterion.operand_type, criterion.uid)
        box.setCurrentIndex(max(box.findData(self.service.selected_criterion), 0))

    def _criterion_chosen(self, index: int) -> None:
        self.service.set_selected_criterion(self.criterion_box.itemData(index))

    def _current_criterion(self) -> str | None:
        return self.criterion_box.currentData()

    def _current_data(self) -> Any:
        if self.tabs.currentIndex() == _SENSITIVITY_TAB:
            return self.service.last_sensitivity
        return self.service.last_monte_carlo

    def _update_header(self, *_args: Any) -> None:
        data = self._current_data()
        self.stale_banner.setVisible(self.service.is_result_stale(data))
        parts = []
        if data is not None:
            if data.elapsed:
                parts.append(f"{data.elapsed:.1f} s")
            if self.tabs.currentIndex() != _SENSITIVITY_TAB:
                parts.append(f"seed {data.seed}")
        self.info_label.setText(" · ".join(parts))
        self.export_button.setEnabled(data is not None)
        self._update_buttons()

    def _update_buttons(self, *_args: Any) -> None:
        idle = self.service.state == "idle"
        self.rerun_button.setEnabled(idle)
        self.inspect_button.setEnabled(
            idle and self.trials_view.selectionModel().hasSelection()
        )
        self.inspect_bar_button.setEnabled(
            idle
            and self._picked is not None
            and self.service.last_sensitivity is not None
        )

    def _show_run_tab(self, kind: str) -> None:
        tab = {"sensitivity": _SENSITIVITY_TAB, "monte_carlo": _MONTE_CARLO_TAB}
        if kind in tab:
            self.tabs.setCurrentIndex(tab[kind])

    def _rerun(self) -> None:
        if self.tabs.currentIndex() == _SENSITIVITY_TAB:
            self.service.run_sensitivity()
        else:
            self.service.run_monte_carlo()

    # -- sensitivity ----------------------------------------------------

    def _tolerance_text(self, tolerance: dict, value: float) -> str:
        family = family_of(tolerance["type"])
        if family is not None:
            unit = unit_for(family, self.service.setup.display_units.get(family))
            if not unit.of_nominal:
                return f"{to_display(value, family, unit.key):+.4g} {unit.label}"
        return f"{value:+.4g} {tolerance['units']}".rstrip()

    def _sensitivity_items(
        self, data: SensitivityData, uid: str
    ) -> list[tuple[TornadoItem, float]]:
        """Return chart items and their squared change, largest first."""
        nominal = data.nominal.get(uid)
        if nominal is None:
            return []
        worst = data.worst_changes(uid)
        sides = {(row["uid"], row["side"]): row for row in data.rows}
        items = []
        for tolerance in data.meta["tolerances"]:
            key = tolerance["uid"]
            pair = (sides[key, "minus"], sides[key, "plus"])
            deltas = [row["criteria"][uid] - nominal for row in pair]
            lines = [tolerance["label"]]
            for row, delta in zip(pair, deltas, strict=True):
                at = self._tolerance_text(tolerance, row["value"])
                lines.append(f"at {at}: Δ = {delta:+.6g}")
            item = TornadoItem(key, tolerance["label"], *deltas, "\n".join(lines))
            items.append((item, worst[key] ** 2))
        items.sort(
            key=lambda entry: math.inf if math.isnan(entry[1]) else entry[1],
            reverse=True,
        )
        return items

    def _fill_sensitivity(self, *_args: Any) -> None:
        data = self.service.last_sensitivity
        uid = self._current_criterion()
        items = [] if data is None else self._sensitivity_items(data, uid)
        shown = items if self.show_all.isChecked() else items[:TOP_TOLERANCES]
        self.tornado.set_items([item for item, _ in shown])
        total = sum(square for _, square in items if math.isfinite(square))
        self.rss_table.setRowCount(len(shown))
        for row, (item, square) in enumerate(shown):
            name = QTableWidgetItem(item.label)
            name.setData(Qt.ItemDataRole.UserRole, item.uid)
            if not math.isfinite(square):
                share = "failed"
            else:
                share = f"{100 * square / total if total else 0.0:.1f}"
            self.rss_table.setItem(row, 0, name)
            self.rss_table.setItem(row, 1, QTableWidgetItem(share))
        if not items:
            self.rss_label.setText("Run a sensitivity analysis to rank tolerances.")
            return
        nominal, rss = data.nominal[uid], data.rss[uid]
        self.rss_label.setText(
            f"RSS predicted Δ = {rss:.4g}  (nominal {nominal:.4g}, "
            f"estimate {nominal + rss:.4g})"
        )

    def _select_from_table(self, row: int, _column: int) -> None:
        item = self.rss_table.item(row, 0)
        self._bar_clicked(item.data(Qt.ItemDataRole.UserRole))

    def _bar_clicked(self, uid: str) -> None:
        self._picked = uid
        self._update_buttons()
        self.service.select_row(uid)

    def inspect_tolerance(self) -> None:
        """Ask the service to rebuild the worse side of the clicked tolerance."""
        data = self.service.last_sensitivity
        uid = self._current_criterion()
        if data is None or self._picked is None or uid not in data.nominal:
            return
        sides = [row for row in data.rows if row["uid"] == self._picked]
        if not sides:
            return

        def change(row: dict) -> float:
            delta = abs(row["criteria"][uid] - data.nominal[uid])
            return math.inf if math.isnan(delta) else delta

        worst = max(sides, key=change)
        self.service.reproduce(row_uid=self._picked, side=worst["side"])

    # -- Monte Carlo ----------------------------------------------------

    def _judged(self, data: MonteCarloData) -> list[tuple[str, str, str, float]]:
        """Return ``(uid, label, op, limit)`` of the criteria with a limit."""
        criteria = self._criteria_by_uid()
        judged = []
        for entry in data.meta["criteria"]:
            criterion = criteria.get(entry["uid"])
            if criterion and criterion.limit_op and criterion.limit is not None:
                judged.append(
                    (entry["uid"], entry["label"], criterion.limit_op, criterion.limit)
                )
        return judged

    def _reset_trials(self) -> None:
        data = self.service.last_monte_carlo
        self._seen, self._passes = 0, {}
        self._history, self._passed = [], []
        self.histogram.bins.clear()
        while self._compensator_layout.count():
            widget = self._compensator_layout.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        self.compensator_histograms = {}
        meta = {} if data is None else data.meta
        criterion = self._criteria_by_uid().get(self._current_criterion())
        self.histogram.set_title(
            self.criterion_box.currentText(),
            None if criterion is None else criterion.limit,
        )
        for compensator in meta.get("compensators", []):
            histogram = McHistogram()
            histogram.set_title(_compensator_header(compensator))
            histogram.set_theme(self._theme)
            self._compensator_layout.addWidget(histogram)
            self.compensator_histograms[compensator["key"]] = histogram
        self.trials_model.set_data(
            [] if data is None else data.records,
            meta.get("criteria", []),
            meta.get("compensators", []),
            self._passed,
        )
        self._clear_filter()
        self._consume_trials()

    def _on_rows(self, _rows: list) -> None:
        data = self.service.last_monte_carlo
        if data is not None and data.records is not self.trials_model.records:
            self.refresh()  # the first rows of a new run
        elif not self._redraw.isActive():
            self._redraw.start()

    def _consume_trials(self) -> None:
        """Add the records that arrived since the last redraw."""
        data = self.service.last_monte_carlo
        if data is None:
            self.cdf.set_values([])
            self.yield_chip.set_yield("No Monte Carlo results yet.", [])
            self.criteria_yield_label.setText("")
            self.failed_label.setText("")
            self.histogram.update()
            return
        new = data.records[self._seen :]
        judged = self._judged(data)
        uid = self._current_criterion()
        for record in new:
            passed = not record["failed"]
            for key, _label, op, limit in judged:
                ok = not record["failed"] and meets(record["criteria"][key], op, limit)
                self._passes[key] = self._passes.get(key, 0) + ok
                passed = passed and ok
            self._passes[""] = self._passes.get("", 0) + passed
            self._passed.append(passed)
            self._seen += 1
            self._history.append(self._passes[""] / self._seen)
        usable = [record for record in new if not record["failed"]]
        failed = len(new) - len(usable)
        self.histogram.bins.add(
            [r["criteria"].get(uid, math.nan) for r in usable], failed
        )
        for key, histogram in self.compensator_histograms.items():
            histogram.bins.add(
                [r["compensators"].get(key, math.nan) for r in usable], failed
            )
        for histogram in (self.histogram, *self.compensator_histograms.values()):
            if data.finished:
                histogram.bins.rebin()
            histogram.update()
        self.cdf.set_values(self.histogram.bins.values)
        self.trials_model.append()
        self._show_yield(data, judged)

    def _yield_counts(self, data: MonteCarloData) -> list[tuple[str, str, int, int]]:
        """Return ``(label, limit text, passed, total)``; the combined one first."""
        judged = self._judged(data)
        if not self._seen:
            return []
        combined = "all criteria" if judged else "trials that did not fail"
        counts = [(combined, "", self._passes.get("", 0), self._seen)]
        counts += [
            (label, f"{op} {limit:g}", self._passes.get(key, 0), self._seen)
            for key, label, op, limit in judged
        ]
        return counts

    def _show_yield(self, data: MonteCarloData, judged: list) -> None:
        counts = self._yield_counts(data)
        if not counts:
            text = "Waiting for trials…"
        elif not judged:
            text = "Set a criterion limit to judge yield."
        else:
            _, _, passed, total = counts[0]
            text = yield_text(passed, total, wilson_interval(passed, total))
        self.yield_chip.set_yield(text, self._history if judged else [])
        self.criteria_yield_label.setText(
            "\n".join(
                f"{label} {limit}: {100 * passed / total:.1f}%"
                for label, limit, passed, total in counts[1:]
            )
        )
        notes = []
        failed = self.histogram.bins.failed
        if failed:
            notes.append(
                f"{failed} failed trials excluded from statistics "
                "(counted as fail for yield)."
            )
        if data.finished and not data.complete:
            notes.append(f"Partial result: {self._seen} of {data.total} trials.")
        self.failed_label.setText(" ".join(notes))

    # -- trials ---------------------------------------------------------

    def _filter_bin(self, low: float, high: float) -> None:
        self.trials_filter.set_filter((self._current_criterion(), low, high))
        self._show_filter(
            f"{self.criterion_box.currentText()} from {low:.4g} to {high:.4g}"
        )

    def _filter_failed(self) -> None:
        self.trials_filter.set_filter(None, failed_only=True)
        self._show_filter("failed trials")

    def _show_filter(self, text: str) -> None:
        self.filter_label.setText(f"Showing {text}")
        self.clear_filter_button.show()
        self.tabs.setCurrentIndex(_TRIALS_TAB)
        if self.trials_filter.rowCount():
            self.trials_view.selectRow(0)  # ready to inspect

    def _clear_filter(self) -> None:
        self.trials_filter.set_filter(None)
        self.filter_label.setText("")
        self.clear_filter_button.hide()

    def inspect_selected(self) -> None:
        """Ask the service to rebuild the selected trial."""
        rows = self.trials_view.selectionModel().selectedRows()
        if rows:
            source = self.trials_filter.mapToSource(rows[0])
            record = self.trials_model.records[source.row()]
            self.service.reproduce(index=record["index"])

    # -- export ---------------------------------------------------------

    def csv_rows(self) -> list[list]:
        """Return the CSV table of the current tab, header row first."""
        data = self._current_data()
        if data is None:
            return []
        if self.tabs.currentIndex() == _SENSITIVITY_TAB:
            return list(_sensitivity_csv(data))
        self._consume_trials()
        if self.tabs.currentIndex() == _TRIALS_TAB:
            return list(self._trials_csv(data))
        rows = [
            ["criterion", "limit", "passed", "trials", "yield [%]"]
            + ["CI low [%]", "CI high [%]", "failed trials"]
        ]
        failed = self.histogram.bins.failed
        for label, limit, passed, total in self._yield_counts(data):
            low, high = wilson_interval(passed, total)
            rows.append(
                [label, limit, passed, total, 100 * passed / total]
                + [100 * low, 100 * high, failed]
            )
        return rows

    def _trials_csv(self, data: MonteCarloData) -> Iterable[list]:
        criteria, compensators = data.meta["criteria"], data.meta["compensators"]
        tolerances = data.meta["tolerances"]
        yield (
            ["trial", "passed", "failed"]
            + [c["label"] for c in criteria]
            + [_compensator_header(c) for c in compensators]
            + [f"{t['label']} [{t['units']}]" for t in tolerances]
        )
        for record, passed in zip(data.records, self._passed, strict=False):
            yield (
                [record["index"], int(passed), int(record["failed"])]
                + [record["criteria"][c["uid"]] for c in criteria]
                + [record["compensators"].get(c["key"], "") for c in compensators]
                + [record["perturbations"][t["uid"]] for t in tolerances]
            )

    def export_csv(self, path: str) -> None:
        """Write the current tab's table as UTF-8 CSV.

        Args:
            path: Destination file.
        """
        with open(path, "w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(self.csv_rows())

    def _export_dialog(self, *_args: Any) -> None:
        if self._current_data() is None:
            return
        name = ("sensitivity", "yield", "trials")[self.tabs.currentIndex()]
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", f"tolerance_{name}.csv", "CSV files (*.csv)"
        )
        if path:
            self.export_csv(path)


def _sensitivity_csv(data: SensitivityData) -> Iterable[list]:
    criteria, compensators = data.meta["criteria"], data.meta["compensators"]
    tolerances = {t["uid"]: t for t in data.meta["tolerances"]}
    yield (
        ["tolerance", "side", "value", "value unit"]
        + [c["label"] for c in criteria]
        + [f"change of {c['label']}" for c in criteria]
        + [_compensator_header(c) for c in compensators]
    )
    for row in data.rows:
        tolerance = tolerances[row["uid"]]
        values = [row["criteria"][c["uid"]] for c in criteria]
        changes = [
            value - data.nominal[c["uid"]]
            for c, value in zip(criteria, values, strict=True)
        ]
        yield (
            [tolerance["label"], row["side"], row["value"], tolerance["units"]]
            + values
            + changes
            + [row["compensators"].get(c["key"], "") for c in compensators]
        )
