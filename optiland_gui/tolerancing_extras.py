"""Wiring of the tolerancing features that live outside the tolerancing docks.

Heat on the lens editor and inspector, inspection of single trials in the
System Viewer, and the report export.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import QFileDialog

from .services.tolerancing_heat import ToleranceHeat

if TYPE_CHECKING:
    from .main_window import MainWindow
    from .panel_manager import PanelManager

logger = logging.getLogger(__name__)

#: Operand type to (display unit, factor from the operand value).
_CRITERION_UNITS = {
    "rms_spot_size": ("µm", 1000.0),
    "rms_wavefront": ("waves", 1.0),
    "f2": ("mm", 1.0),
}


def trial_banner(data: dict, setup: Any, selected: str | None) -> str:
    """Return the viewer banner of a reproduced trial.

    Args:
        data: The ``reproduced`` payload of the service.
        setup: The tolerancing setup, for names.
        selected: Uid of the criterion to quote.
    """
    if data.get("index") is not None:
        parts = [f"Inspecting trial #{data['index']}"]
    else:
        row = next((r for r in setup.rows if r.uid == data.get("row_uid")), None)
        name = "tolerance" if row is None else row.type.replace("_", " ")
        parts = [f"Inspecting {name} at its {data.get('side')} limit"]
    values = data.get("criteria") or {}
    uid = selected if selected in values else next(iter(values), None)
    criterion = next((c for c in setup.criteria if c.uid == uid), None)
    if criterion is not None:
        unit, factor = _CRITERION_UNITS.get(criterion.operand_type, ("", 1.0))
        label = criterion.label or criterion.operand_type
        parts.append(f"{label} {values[uid] * factor:.4g} {unit}".rstrip())
    if data.get("stale"):
        parts.append("earlier design")
    parts.append("Esc to exit")
    return " · ".join(parts)


def report_path(path: str, chosen_filter: str) -> str:
    """Return the report destination with the extension of the chosen format.

    Args:
        path: Path typed in the save dialog.
        chosen_filter: Name filter selected there.
    """
    suffix = Path(path).suffix.lower()
    if "pdf" in chosen_filter.lower():
        if suffix in (".html", ".htm"):
            return str(Path(path).with_suffix(".pdf"))
        return path if suffix == ".pdf" else path + ".pdf"
    return path if suffix in (".html", ".htm", ".pdf") else path + ".html"


class TolerancingExtras(QObject):
    """Connects the tolerancing service to the lens views and the menus.

    Args:
        window: The main window.
        panels: Its panel manager; the tolerancing service must exist.
    """

    _reportWritten = Signal(str, str)

    def __init__(self, window: MainWindow, panels: PanelManager) -> None:
        super().__init__(window)
        self.window = window
        self.panels = panels
        self.service = panels.tolerancing_service
        self.heat = ToleranceHeat(self.service, window.connector, self)
        self.report_thread: threading.Thread | None = None
        panels.lens_editor.set_tolerance_heat(self.heat)
        panels.surface_inspector.set_tolerance_heat(self.heat)
        if panels.tolerancing_results_panel is not None:
            panels.tolerancing_results_panel.set_heat(self.heat)

        self.heat_action = QAction("Tolerance &heat", window)
        self.heat_action.setCheckable(True)
        self.heat_action.setChecked(self.heat.enabled)
        self.heat_action.toggled.connect(self.heat.set_enabled)
        self.heat.changed.connect(
            lambda: self.heat_action.setChecked(self.heat.enabled)
        )
        self.report_action = QAction("Tolerance &report…", window)
        self.report_action.triggered.connect(lambda _=False: self.export_report())
        self._reportWritten.connect(self._on_report_written)

        self.escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), window)
        self.escape.setEnabled(False)
        self.escape.activated.connect(self.end_inspection)
        self.viewer.inspectionEnded.connect(lambda: self.escape.setEnabled(False))
        self.service.reproduced.connect(self.inspect)
        for dock in (panels.tolerancing_dock, panels.tolerancing_results_dock):
            dock.visibilityChanged.connect(
                lambda _: QTimer.singleShot(0, self._check_left_workspace)
            )

    @property
    def viewer(self) -> Any:
        """The 2D viewer."""
        return self.panels.viewer_panel.viewer2D

    @Slot(object)
    def inspect(self, data: dict) -> None:
        """Show a reproduced trial in the System Viewer.

        Args:
            data: The ``reproduced`` payload of the service.
        """
        from optiland.optic import Optic

        try:
            optic = Optic.from_dict(data["optic"])
        except Exception as exc:  # reported, the design stays on screen
            logger.warning("Cannot rebuild the trial", exc_info=True)
            self._notify(f"Cannot show the trial: {exc}", "error")
            return
        dock = self.panels.viewer_dock
        dock.show()
        dock.raise_()
        self.panels.viewer_panel.tabWidget.setCurrentIndex(0)
        banner = trial_banner(data, self.service.setup, self.service.selected_criterion)
        self.viewer.show_inspection(optic, banner)
        self.escape.setEnabled(True)

    def end_inspection(self) -> None:
        """Return the System Viewer to the design."""
        self.escape.setEnabled(False)
        self.viewer.end_inspection()

    def _check_left_workspace(self) -> None:
        docks = (self.panels.tolerancing_dock, self.panels.tolerancing_results_dock)
        if self.viewer.inspecting and all(dock.isHidden() for dock in docks):
            self.end_inspection()

    def export_report(self, path: str | None = None) -> None:
        """Write the HTML or PDF report without blocking the window.

        Args:
            path: Destination; asked for when None.
        """
        from .services.tolerancing_report import collect_report, write_report

        if self.report_thread is not None and self.report_thread.is_alive():
            self._notify("A report is still being written.", "info")
            return
        if path is None:
            path, chosen = QFileDialog.getSaveFileName(
                self.window,
                "Tolerance report",
                "tolerance_report.html",
                "HTML report (*.html);;PDF (*.pdf)",
            )
            if not path:
                return
            path = report_path(path, chosen)
        optic = self.window.connector.get_optic()
        report = collect_report(self.service, getattr(optic, "name", "") or "")

        def work() -> None:
            error = ""
            try:
                write_report(report, path)
            except Exception as exc:  # shown to the user
                logger.warning("Report export failed", exc_info=True)
                error = str(exc) or type(exc).__name__
            self._reportWritten.emit(path, error)

        self.report_thread = threading.Thread(target=work, name="tolerance-report")
        self.report_thread.start()

    @Slot(str, str)
    def _on_report_written(self, path: str, error: str) -> None:
        if error:
            self._notify(f"Report export failed: {error}", "error")
        else:
            self._notify(f"Report written to {path}", "info")

    def _notify(self, message: str, level: str) -> None:
        manager = getattr(self.window, "toast_manager", None)
        if manager is not None:
            manager.notify(message, level)
