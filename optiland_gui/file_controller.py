"""File actions of the main window: new, open, save, import, export, samples."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QFileDialog, QMessageBox

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.optic import Optic

    from .main_window import MainWindow
    from .optiland_connector import OptilandConnector

logger = logging.getLogger(__name__)


class FileController:
    """Asks for paths and confirmations and hands the work to the connector.

    Args:
        window: The main window, parent of every dialog.
        show_file_name: Shows the current file in the title bar.
    """

    def __init__(self, window: MainWindow, show_file_name: Callable[[], None]) -> None:
        self._window = window
        self._show_file_name = show_file_name

    @property
    def connector(self) -> OptilandConnector:
        """The document facade of the window."""
        return self._window.connector

    def new(self) -> None:
        """Start a new system after confirming that unsaved work may go."""
        if not self.confirm_discard_changes():
            return
        self.connector.new_system()
        self._show_file_name()
        logger.debug("New System action triggered")

    def open(self) -> None:
        """Open a file picked in a dialog."""
        if not self.confirm_discard_changes():
            return
        filepath, _ = QFileDialog.getOpenFileName(
            self._window,
            "Open Optiland System",
            "",
            "Optiland JSON Files (*.json);;Zemax Files (*.zmx);;All Files (*)",
        )
        if filepath:
            self.connector.file_operations.request_load(filepath)
            self._show_file_name()
            logger.debug("Open System action triggered: %s", filepath)

    def save(self) -> None:
        """Save to the current file path, or ask for one."""
        current_path = self.connector.get_current_filepath()
        if current_path:
            self.connector.save_optic_to_file(current_path)
            self._window.home_controller.after_save(current_path)
            self._show_file_name()
            logger.debug("Save System action triggered: %s", current_path)
        else:
            self.save_as()

    def save_as(self) -> None:
        """Save to a file picked in a dialog."""
        filepath, selected_filter = QFileDialog.getSaveFileName(
            self._window,
            "Save Optiland System As...",
            "",
            "Optiland JSON Files (*.json);;All Files (*)",
        )
        if filepath:
            if (
                not filepath.lower().endswith(".json")
                and "(*.json)" in selected_filter.split(";;")[0]
            ):
                filepath += ".json"
            self.connector.save_optic_to_file(filepath)
            self._window.home_controller.after_save(filepath)
            self._show_file_name()
            logger.debug("Save System As action triggered: %s", filepath)

    def import_zemax(self) -> None:
        """Show a file dialog and import a Zemax .zmx file."""
        if not self.confirm_discard_changes():
            return
        filepath, _ = QFileDialog.getOpenFileName(
            self._window,
            "Import Zemax File",
            "",
            "Zemax Files (*.zmx);;All Files (*)",
        )
        if filepath:
            self.connector.file_operations.request_load(filepath, "zemax")
            self._show_file_name()

    def import_codev(self) -> None:
        """Show a file dialog and import a CODE V .seq file."""
        if not self.confirm_discard_changes():
            return
        filepath, _ = QFileDialog.getOpenFileName(
            self._window,
            "Import CODE V File",
            "",
            "CODE V Files (*.seq);;All Files (*)",
        )
        if filepath:
            self.connector.file_operations.request_load(filepath, "codev")
            self._show_file_name()

    def _export_title(self, program: str) -> str:
        """Say in the title which configuration the file will contain."""
        name = self.connector.configurations.active_view.name
        note = f" · Exports the configuration {name} only." if name else ""
        return f"Export to {program}{note}"

    def export_zemax(self) -> None:
        """Show a file dialog and export the current system as a Zemax .zmx file."""
        filepath, _ = QFileDialog.getSaveFileName(
            self._window,
            self._export_title("Zemax"),
            "",
            "Zemax Files (*.zmx);;All Files (*)",
        )
        if filepath:
            if not filepath.lower().endswith(".zmx"):
                filepath += ".zmx"
            self.connector.export_zemax(filepath)

    def export_codev(self) -> None:
        """Show a file dialog and export the current system as a CODE V .seq file."""
        filepath, _ = QFileDialog.getSaveFileName(
            self._window,
            self._export_title("CODE V"),
            "",
            "CODE V Files (*.seq);;All Files (*)",
        )
        if filepath:
            if not filepath.lower().endswith(".seq"):
                filepath += ".seq"
            self.connector.export_codev(filepath)

    def confirm_discard_changes(self) -> bool:
        """Offer to save unsaved changes before they are replaced or closed.

        Returns:
            ``True`` if the caller may go on (saved, discarded or nothing to
            save), ``False`` if the user cancelled or the save did not finish.
        """
        if not self.connector.is_modified():
            return True
        path = self.connector.get_current_filepath()
        name = os.path.basename(path) if path else "Untitled"
        edits = self.connector.edits_since_save()
        buttons = QMessageBox.StandardButton
        reply = QMessageBox.question(
            self._window,
            "Unsaved changes",
            f"Save changes to {name}?\n\n"
            f"{edits} edit{'s' if edits != 1 else ''} since last save",
            buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save,
        )
        if reply == buttons.Save:
            self.save()
            return not self.connector.is_modified()
        return reply == buttons.Discard

    def load_sample(self, optic_class: type[Optic]) -> bool:
        """Instantiate and load the selected sample class.

        Args:
            optic_class: The sample :class:`~optiland.optic.Optic` subclass to load.

        Returns:
            ``True`` if the sample was loaded, ``False`` if cancelled or failed.
        """
        if not self.confirm_discard_changes():
            return False
        try:
            optic_instance = optic_class()
            self.connector.load_optic_from_object(optic_instance)
            print(f"Loaded sample: {optic_class.__name__}")
            return True

        except Exception as e:
            logger.debug("Could not load the sample.", exc_info=True)
            msg = f"Could not load sample '{optic_class.__name__}': {e}"
            if self._window.toast_manager:
                self._window.toast_manager.notify(msg, "error")
            else:
                QMessageBox.critical(self._window, "Sample Load Error", msg)
            return False
