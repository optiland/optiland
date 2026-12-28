"""File I/O service for the Optiland GUI.

Handles loading and saving Optiland JSON files, importing Zemax files,
and all file-path state. ``SpecialFloatEncoder`` and ``json_inf_nan_hook``
live here so that the JSON serialisation logic is co-located with the file
operations that use it.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.fileio import (
    load_codev_file,
    load_zemax_file,
    save_codev_file,
    save_zemax_file,
)
from optiland.optic import Optic

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland_gui.services.calculation_jobs import CalculationJobs
    from optiland_gui.services.document import Document
    from optiland_gui.services.material_library import EmbedReport

logger = logging.getLogger(__name__)


class SpecialFloatEncoder(json.JSONEncoder):
    """JSON encoder that serialises ``inf`` and ``nan`` as strings.

    The standard ``json`` module raises ``ValueError`` for these values.
    This encoder converts them to the string tokens ``"Infinity"``,
    ``"-Infinity"``, and ``"NaN"`` so that round-tripping through JSON is
    lossless when combined with :func:`json_inf_nan_hook`.
    """

    def _encode_special_float(self, f: float) -> str | None:
        """Return a string token for a special float, or ``None`` if normal.

        Args:
            f: The float value to inspect.

        Returns:
            A string token for special floats, or ``None`` for ordinary ones.
        """
        if f == float("inf"):
            return "Infinity"
        if f == float("-inf"):
            return "-Infinity"
        if be.isnan(f):
            return "NaN"
        return None

    def default(self, obj: object) -> object:
        """Encode an object, handling special floats and array-like types.

        Args:
            obj: The object to encode.

        Returns:
            A JSON-serialisable representation of *obj*.
        """
        if isinstance(obj, float):
            encoded = self._encode_special_float(obj)
            if encoded is not None:
                return encoded

        if hasattr(obj, "item") and isinstance(obj.item(), float):
            encoded = self._encode_special_float(obj.item())
            if encoded is not None:
                return encoded

        try:
            return super().default(obj)
        except TypeError:
            if hasattr(obj, "tolist"):
                return obj.tolist()
            return str(obj)


def json_inf_nan_hook(dct: dict) -> dict:
    """``object_hook`` that converts special float string tokens back to floats.

    Args:
        dct: A decoded JSON object dictionary.

    Returns:
        The same dictionary with ``"Infinity"``, ``"-Infinity"``, and
        ``"NaN"`` string values replaced with the corresponding Python floats.
    """
    for k, v in dct.items():
        if isinstance(v, str):
            if v == "Infinity":
                dct[k] = float("inf")
            elif v == "-Infinity":
                dct[k] = float("-inf")
            elif v == "NaN":
                dct[k] = float("nan")
    return dct


class FileService:
    """Manages all file I/O operations for the Optiland GUI.

    Responsibilities include loading Optiland JSON files, saving to JSON,
    importing Zemax ``.zmx`` files, and tracking the current file path.

    Args:
        document: The open document.
        jobs: The queue that opens files in the background.
        notify: Shows a toast: ``notify(message, severity, sub_message=None)``.
    """

    def __init__(
        self, document: Document, jobs: CalculationJobs, notify: Callable[..., None]
    ) -> None:
        self._document = document
        self._notify = notify
        self._current_filepath: str | None = None
        self.pending_embedded: list[dict] = []
        from optiland_gui.services.file_operations import FileOperations

        self.operations = FileOperations(self, document, jobs)

    # ------------------------------------------------------------------
    # Toast helper
    # ------------------------------------------------------------------

    def _toast(self, message: str, severity: str, sub: str | None = None) -> None:
        """Forward *message* to the application's toast manager if available."""
        self._notify(message, severity, sub_message=sub)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def new_system(self) -> None:
        """Resets the workspace to a blank default optical system.

        Clears the undo/redo stacks, creates a new :class:`~optiland.optic.Optic`,
        initialises a default 3-surface structure, and emits the appropriate
        signals.
        """
        self.operations.cancel_pending()
        self._document.undo_stack.clear_stacks()
        self._document.optic = Optic("New Untitled System")
        self._document.initialize(self._document.optic, blank=True)
        # New lenses fill the real stop. Opened files keep their own setting.
        self._document.optic.ray_tracer.set_aiming("robust")
        self._current_filepath = None
        self.pending_embedded = []
        self._document.set_modified(False)
        self._document.notify_change("replacement")
        self._restore_gui(None)

    def load(self, filepath: str) -> None:
        """Load an optical system from *filepath*.

        Supports Optiland JSON (``.json``) and Zemax (``.zmx``) files.
        On success, the undo/redo stack is cleared and ``opticLoaded`` is
        emitted. A failed parse or validation preserves the current document.

        Args:
            filepath: Absolute path to the file to load.
        """
        self.operations.cancel_pending()
        try:
            gui = None
            embedded_report = None
            _name, extension = os.path.splitext(filepath)
            if extension.lower() == ".zmx":
                candidate = load_zemax_file(filepath)
                current_filepath = None
            else:
                with open(filepath, encoding="utf-8") as f:
                    data = json.load(f, object_hook=json_inf_nan_hook)
                gui = data.get("gui")
                embedded_report = self._register_embedded(gui)
                candidate = Optic.from_dict(data)
                current_filepath = filepath
            self._publish_candidate(
                candidate,
                current_filepath,
                modified=False,
                gui=gui,
                embedded_report=embedded_report,
            )
            self._toast(f"Opened \u2014 {os.path.basename(filepath)}", "info")
        except Exception as e:
            logger.debug("Load failed.", exc_info=True)
            self._toast(f"Load failed: {e}", "error", sub=filepath)

    def save(self, filepath: str) -> None:
        """Save the current optical system to *filepath* as Optiland JSON.

        On success, updates the current file path and clears the modified flag.
        On failure, shows an error message box.

        Args:
            filepath: Absolute path to write to.
        """
        try:
            data = self._document.capture()
            data["gui"] = self._document.gui_state.capture()
            from optiland_gui.services.material_library import embed_in_gui

            embed_in_gui(data["gui"], self._document.optic)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, cls=SpecialFloatEncoder)
            self._current_filepath = filepath
            self._document.set_modified(False)
            self._toast(f"Saved \u2014 {os.path.basename(filepath)}", "success")
        except Exception as e:
            logger.debug("Save failed.", exc_info=True)
            self._toast(f"Save failed: {e}", "error", sub=filepath)

    def load_from_object(self, optic_instance: Optic) -> None:
        """Load an optical system from an already-instantiated Optic object.

        Serialises the optic to a dict and reconstructs it so the connector
        owns its own copy. Clears the undo/redo stack and emits ``opticLoaded``
        and ``opticChanged``.

        Args:
            optic_instance: An instantiated :class:`~optiland.optic.Optic` to load.
        """
        self.operations.cancel_pending()
        try:
            optic_data = optic_instance.to_dict()
            candidate = Optic.from_dict(optic_data)
            self._publish_candidate(candidate, None, modified=True)
        except Exception as e:
            logger.debug("Could not load the system object.", exc_info=True)
            self._toast(f"Failed to load system from sample object: {e}", "error")

    def _import_file(
        self, loader: Callable[[str], Optic], filepath: str, label: str
    ) -> None:
        """Load *filepath* with *loader* and publish it as the current system.

        Args:
            loader: Function that reads *filepath* and returns an ``Optic``.
            filepath: Path of the file to import.
            label: Format name used in the error toast.
        """
        self.operations.cancel_pending()
        try:
            candidate = loader(filepath)
            self._publish_candidate(candidate, None, modified=True)
        except Exception as e:
            logger.debug("Import failed.", exc_info=True)
            self._toast(f"Failed to import {label} file from {filepath}: {e}", "error")

    def _export_file(
        self, saver: Callable[[Optic, str], object], filepath: str, label: str
    ) -> None:
        """Write the current system to *filepath* with *saver*.

        Args:
            saver: Function taking ``(optic, filepath)`` that writes the file.
            filepath: Destination path.
            label: Format name used in the error toast.
        """
        try:
            optic = self._document.optic
            if optic is None:
                self._toast("No optical system loaded to export.", "warning")
                return
            saver(optic, filepath)
        except Exception as e:
            logger.debug("Export failed.", exc_info=True)
            self._toast(f"Failed to export {label} file to {filepath}: {e}", "error")

    def import_zemax(self, filepath: str) -> None:
        """Import a Zemax ``.zmx`` file, replacing the current system.

        Clears the undo/redo stack. The current file path is set to ``None``
        because the imported system has no associated JSON file.

        Args:
            filepath: Path to the ``.zmx`` file to import.
        """
        self._import_file(load_zemax_file, filepath, "Zemax")

    def import_codev(self, filepath: str) -> None:
        """Import a CODE V ``.seq`` file, replacing the current system.

        Clears the undo/redo stack. The current file path is set to ``None``
        because the imported system has no associated JSON file.

        Args:
            filepath: Path to the ``.seq`` file to import.
        """
        self._import_file(load_codev_file, filepath, "CODE V")

    def export_zemax(self, filepath: str) -> None:
        """Export the current system to a Zemax ``.zmx`` file.

        This is a non-destructive export: it does not update
        :attr:`_current_filepath` or modify the modified flag.

        Args:
            filepath: Destination path for the ``.zmx`` file.
        """
        self._export_file(save_zemax_file, filepath, "Zemax")

    def export_codev(self, filepath: str) -> None:
        """Export the current system to a CODE V ``.seq`` file.

        This is a non-destructive export: it does not update
        :attr:`_current_filepath` or modify the modified flag.

        Args:
            filepath: Destination path for the ``.seq`` file.
        """
        self._export_file(save_codev_file, filepath, "CODE V")

    def get_current_filepath(self) -> str | None:
        """Return the path of the last successfully saved/loaded JSON file.

        Returns:
            The file path string, or ``None`` if the system has never been
            saved to or loaded from a file in this session.
        """
        return self._current_filepath

    def _register_embedded(self, gui: dict | None) -> EmbedReport | None:
        """Register glasses embedded in a lens file for this session.

        Returns the report, or None when the file embeds nothing.
        """
        from optiland_gui.services.material_library import (
            embedded_entries,
            register_embedded,
        )

        entries = embedded_entries(gui)
        self.pending_embedded = entries
        if not entries:
            return None
        return register_embedded(entries)

    def _announce_embedded(self, report: EmbedReport | None) -> None:
        """Toast how many custom glasses the file brought in."""
        if report is None:
            return
        if report.loaded:
            n = report.loaded
            self._toast(
                f"{n} custom glass{'es' if n != 1 else ''} loaded from file",
                "info",
                sub="Add to library: Materials > Library",
            )
        if report.clashes:
            self._toast(
                "Custom glass differs from your library; the file's version "
                f"is used: {', '.join(report.clashes)}",
                "warning",
            )
        for name, message in report.failed:
            self._toast(f"Embedded glass {name} not loaded: {message}", "warning")

    def add_embedded_to_library(self, root: str | None = None) -> int:
        """Write the glasses of the last loaded file into the user library.

        Args:
            root: Library folder; defaults to ``~/.optiland/catalogs``.

        Returns:
            The number of glasses written.
        """
        from optiland_gui.services.material_library import add_embedded_to_library

        report = add_embedded_to_library(getattr(self, "pending_embedded", []), root)
        return len(report.written)

    def _restore_gui(self, data: dict | None) -> None:
        """Restore the GUI setup saved with a lens; problems only warn."""
        for warning in self._document.gui_state.restore(data):
            self._toast(warning, "warning")

    def _publish_candidate(
        self,
        candidate,
        filepath,
        *,
        modified,
        validated=False,
        gui: dict | None = None,
        embedded_report: EmbedReport | None = None,
    ):
        """Validate before changing document ownership, history or path state."""
        if not validated:
            self._document.initialize(candidate)
        self._document.optic = candidate
        self._document.undo_stack.clear_stacks()
        self._current_filepath = filepath
        self._document.set_modified(modified)
        self._document.notify_change("replacement")
        if embedded_report is None:
            embedded_report = self._register_embedded(gui)
        self._restore_gui(gui)
        self._announce_embedded(embedded_report)
