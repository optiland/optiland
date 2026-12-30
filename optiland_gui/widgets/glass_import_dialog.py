"""Dialog that imports glasses (AGF, refractiveindex.info YAML, CSV).

The user picks a file and a target catalog, reviews the parsed glasses in a
table with an n(lambda) plot, and commits. Files are written to
``<root>/<catalog>/`` (``~/.optiland/catalogs`` by default) and registered
with ``MaterialRegistry``. Parsing runs in a worker thread.
"""

from __future__ import annotations

import logging
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.material_library import (
    ImportedGlass,
    parse_import,
    safe_name,
    user_catalogs_root,
    write_catalog,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

FORMATS = (
    ("Auto (by extension)", None),
    ("AGF", "agf"),
    ("YAML", "yaml"),
    ("CSV", "csv"),
)


class _ParseThread(QThread):
    """Parse an import file off the GUI thread."""

    parsed = Signal(object)
    failed = Signal(str)

    def __init__(self, path: str, fmt: str | None, parent: Any = None) -> None:
        super().__init__(parent)
        self._path, self._fmt = path, fmt

    def run(self) -> None:  # noqa: D102
        try:
            self.parsed.emit(parse_import(self._path, self._fmt))
        except Exception as exc:
            logger.debug("Could not read the glass file.", exc_info=True)
            self.failed.emit(str(exc))


class DispersionPlot(QWidget):
    """Tiny QPainter plot of n versus wavelength."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("GlassImportPlot")
        self.setMinimumSize(260, 150)
        self._w = np.zeros(0)
        self._n = np.zeros(0)

    def set_curve(self, wavelengths: np.ndarray, n: np.ndarray) -> None:
        """Set the curve (micrometres, index) and repaint."""
        ok = np.isfinite(wavelengths) & np.isfinite(n)
        self._w, self._n = np.asarray(wavelengths)[ok], np.asarray(n)[ok]
        self.update()

    @property
    def has_curve(self) -> bool:
        """Whether a curve is set."""
        return self._w.size >= 2

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        text = self.palette().color(self.foregroundRole())
        area = QRectF(self.rect()).adjusted(40, 10, -10, -24)
        frame = QColor(text)
        frame.setAlpha(80)
        painter.setPen(QPen(frame, 1))
        painter.drawRect(area)
        if not self.has_curve:
            painter.setPen(text)
            painter.drawText(self.rect(), Qt.AlignCenter, "Select a glass")
            return
        w0, w1 = float(self._w.min()), float(self._w.max())
        n0, n1 = float(self._n.min()), float(self._n.max())
        if n1 - n0 < 1e-9:
            n0, n1 = n0 - 0.01, n1 + 0.01
        pts = [
            (
                area.left() + (w - w0) / (w1 - w0 or 1.0) * area.width(),
                area.bottom() - (n - n0) / (n1 - n0) * area.height(),
            )
            for w, n in zip(self._w, self._n, strict=True)
        ]
        painter.setPen(QPen(QColor("#2BB5A3"), 1.6))
        for (xa, ya), (xb, yb) in zip(pts, pts[1:], strict=False):
            painter.drawLine(int(xa), int(ya), int(xb), int(yb))
        painter.setPen(text)
        painter.drawText(
            self.rect().adjusted(0, 0, 0, -4),
            Qt.AlignBottom | Qt.AlignHCenter,
            f"{w0:.2f} - {w1:.2f} µm",
        )
        painter.drawText(2, int(area.top()) + 8, f"{n1:.4f}")
        painter.drawText(2, int(area.bottom()), f"{n0:.4f}")


class GlassImportDialog(QDialog):
    """Import glasses into a user catalog.

    Args:
        parent: Owner widget.
        root: Library folder; tests pass a temporary directory.
        registry: ``MaterialRegistry`` to register into (default: singleton).

    Signals:
        catalogChanged: Catalog key after a successful import; refresh the
            glass index and the map.
    """

    catalogChanged = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        root: str | pathlib.Path | None = None,
        registry: Any = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("GlassImportDialog")
        self.setWindowTitle("Import glasses")
        self._root = pathlib.Path(root) if root is not None else user_catalogs_root()
        self._registry = registry
        self._glasses: list[ImportedGlass] = []
        self._thread: _ParseThread | None = None
        self.last_error = ""

        self.path_edit = QLineEdit(self)
        self.path_edit.setPlaceholderText("AGF, refractiveindex.info YAML or CSV file")
        browse = QPushButton("Browse…", self)
        browse.clicked.connect(self._browse)
        self.format_combo = QComboBox(self)
        for label, _ in FORMATS:
            self.format_combo.addItem(label)
        self.catalog_edit = QLineEdit(self)
        self.catalog_edit.setPlaceholderText("catalog name, e.g. mycatalog")
        self.catalog_edit.textChanged.connect(self._update_buttons)
        load = QPushButton("Read file", self)
        load.clicked.connect(lambda: self.start_parse(self.path_edit.text()))

        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(["Name", "nd", "Vd", "Range (µm)", "Note"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_selection)
        self.plot = DispersionPlot(self)
        self.status = QLabel("", self)
        self.status.setObjectName("GlassImportStatus")

        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel, self)
        self.import_button = self.buttons.addButton(
            "Import", QDialogButtonBox.AcceptRole
        )
        self.import_button.setEnabled(False)
        self.buttons.accepted.connect(self.commit)
        self.buttons.rejected.connect(self.reject)

        top = QHBoxLayout()
        top.addWidget(self.path_edit, 1)
        top.addWidget(browse)
        top.addWidget(self.format_combo)
        top.addWidget(load)
        form = QFormLayout()
        form.addRow("Target catalog", self.catalog_edit)
        middle = QHBoxLayout()
        middle.addWidget(self.table, 3)
        middle.addWidget(self.plot, 2)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(form)
        lay.addLayout(middle, 1)
        lay.addWidget(self.status)
        lay.addWidget(self.buttons)
        self.resize(820, 440)

    # -- parsing ------------------------------------------------------------

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import glasses",
            "",
            "Glass files (*.agf *.yml *.yaml *.csv *.txt);;All files (*)",
        )
        if path:
            self.path_edit.setText(path)
            self.start_parse(path)

    def start_parse(self, path: str) -> None:
        """Parse ``path`` in a worker thread; the table fills on completion."""
        if not path.strip():
            return
        fmt = FORMATS[self.format_combo.currentIndex()][1]
        self.status.setText("Reading…")
        self.import_button.setEnabled(False)
        thread = _ParseThread(path.strip(), fmt, self)
        thread.parsed.connect(self.set_glasses)
        thread.failed.connect(self._on_failed)
        self._thread = thread
        thread.start()

    def wait(self, msecs: int = 30000) -> None:
        """Wait for a running parse (tests)."""
        if self._thread is not None:
            self._thread.wait(msecs)

    def _on_failed(self, message: str) -> None:
        self.last_error = message
        self.set_glasses([])
        self.status.setText(f"Could not read file: {message}")

    def set_glasses(self, glasses: Sequence[ImportedGlass]) -> None:
        """Show parsed glasses in the preview table."""
        self._glasses = list(glasses)
        self.table.setRowCount(len(self._glasses))
        for i, g in enumerate(self._glasses):
            rng = (
                "—"
                if g.lambda_min is None or g.lambda_max is None
                else f"{g.lambda_min:.3f} - {g.lambda_max:.3f}"
            )
            cells = (
                g.name,
                "—" if g.nd is None else f"{g.nd:.5f}",
                "—" if g.vd is None else f"{g.vd:.2f}",
                rng,
                g.note,
            )
            for j, text in enumerate(cells):
                self.table.setItem(i, j, QTableWidgetItem(text))
        if self._glasses:
            self.status.setText(f"{len(self._glasses)} glass(es) found")
            self.table.selectRow(0)
        else:
            self.plot.set_curve(np.zeros(0), np.zeros(0))
        if not self.catalog_edit.text().strip() and self.path_edit.text().strip():
            self.catalog_edit.setText(
                safe_name(pathlib.Path(self.path_edit.text()).stem)
            )
        self._update_buttons()

    @property
    def glasses(self) -> list[ImportedGlass]:
        """The parsed glasses."""
        return list(self._glasses)

    def _on_selection(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows and rows[0].row() < len(self._glasses):
            self.plot.set_curve(*self._glasses[rows[0].row()].curve())

    def _selected_glasses(self) -> list[ImportedGlass]:
        rows = sorted(i.row() for i in self.table.selectionModel().selectedRows())
        return [self._glasses[r] for r in rows] if rows else list(self._glasses)

    def _update_buttons(self) -> None:
        self.import_button.setEnabled(
            bool(self._glasses and self.catalog_edit.text().strip())
        )

    # -- commit ---------------------------------------------------------------

    def commit(self) -> None:
        """Write the selected (or all) glasses and close."""
        catalog = self.catalog_edit.text().strip()
        if not catalog or not self._glasses:
            return
        try:
            report = write_catalog(
                self._root,
                catalog,
                self._selected_glasses(),
                overwrite=True,
                registry=self._registry,
            )
        except Exception as exc:
            logger.debug("Glass import failed.", exc_info=True)
            self.last_error = str(exc)
            self.status.setText(f"Import failed: {exc}")
            return
        self.status.setText(f"{len(report.written)} written")
        self.catalogChanged.emit(safe_name(catalog).lower())
        self.accept()
