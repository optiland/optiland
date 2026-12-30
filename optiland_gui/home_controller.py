"""Glue between the Home page, the recent-files list and the main window.

Kept out of ``main_window.py`` so the window only needs a one-line hook. The
controller owns no widgets besides the *Open recent* submenu it fills.
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import TYPE_CHECKING

from PySide6.QtCore import QSettings

from optiland_gui.config import APPLICATION_NAME, ORGANIZATION_NAME
from optiland_gui.home_panel import TEMPLATES
from optiland_gui.services import preferences as prefs
from optiland_gui.services.recent_files import RecentFiles, recent_files

if TYPE_CHECKING:
    from PySide6.QtWidgets import QMenu

    from optiland_gui.home_panel import HomePanel
    from optiland_gui.main_window import MainWindow
    from optiland_gui.services.recovery import RecoveryInfo, RecoveryService

logger = logging.getLogger(__name__)

#: ``QSettings`` key remembering the workspace that was open at exit.
LAST_WORKSPACE_KEY = "layout/last_workspace"


class HomeController:
    """Connects :class:`HomePanel` to file actions and keeps recents current."""

    def __init__(
        self,
        window: MainWindow,
        panel: HomePanel,
        recents: RecentFiles | None = None,
        recent_menu: QMenu | None = None,
    ) -> None:
        """Wire the page.

        Args:
            window: The main window (actions and connector are used).
            panel: The Home page.
            recents: Recent-file list; defaults to the process-wide one.
            recent_menu: The *File > Open recent* submenu to fill.
        """
        self.window = window
        self.panel = panel
        self.recents = recents or recent_files()
        self.recent_menu = recent_menu
        panel.newRequested.connect(self.new_from_template)
        panel.openRequested.connect(self._open_dialog)
        panel.openPathRequested.connect(self.open_path)
        panel.sampleRequested.connect(self.open_sample)
        window.connector.opticLoaded.connect(self.record_current_file)
        panel.set_tips(self.tips())
        if recent_menu is not None:
            recent_menu.aboutToShow.connect(self.fill_recent_menu)
            self.fill_recent_menu()
            self.recents.changed.connect(self.fill_recent_menu)

    @staticmethod
    def tips() -> list[str]:
        """Return one-line tips drawn from the help registry."""
        from optiland_gui.help.registry import get_help

        keys = (
            "action.undo",
            "action.analysis_run_all",
            "action.optimization_run",
            "action.surface_insert_before",
            "action.materials_library",
        )
        entries = [get_help(key) for key in keys]
        return [f"{e.title}: {e.body}" for e in entries if e is not None]

    # -- actions -------------------------------------------------------
    def _to_design(self) -> None:
        self.window.show_workspace("design")

    def new_from_template(self, key: str) -> None:
        """Start a new design from template *key* (see ``TEMPLATES``)."""
        if not self.window.files.confirm_discard_changes():
            return
        classes = {k: cls for k, _label, cls in TEMPLATES}
        class_name = classes.get(key)
        if class_name is None:
            self.window.connector.new_system()
        else:
            import optiland.samples as samples

            self.window.connector.load_optic_from_object(getattr(samples, class_name)())
        self._to_design()

    def _open_dialog(self) -> None:
        self.window.open_system_action()
        if self.window.connector.file_operations.busy:
            self._to_design()

    def open_path(self, path: str) -> None:
        """Open a recent file after confirming that unsaved work may go."""
        if not self.window.files.confirm_discard_changes():
            return
        self.window.connector.file_operations.request_load(path)
        self._to_design()

    def open_sample(self, key: str) -> None:
        """Load the gallery sample ``module:Class``."""
        module, _, name = key.partition(":")
        if self.window.files.load_sample(
            getattr(importlib.import_module(module), name)
        ):
            self._to_design()

    def shutdown(self) -> None:
        """Stop background thumbnail work on the Home page."""
        self.panel.shutdown()

    # -- recovery ------------------------------------------------------
    def attach_recovery(self, service: RecoveryService) -> None:
        """Offer unsaved work from an earlier session on the Home page.

        Args:
            service: The running session's recovery service.
        """
        self.recovery = service
        self._offered: RecoveryInfo | None = None
        self.panel.recoveryRestoreRequested.connect(self.restore_recovery)
        self.panel.recoveryDiscardRequested.connect(self.discard_recovery)
        service.found.connect(self._offer_recovery)
        service.scan()

    def _offer_recovery(self, entries: list) -> None:
        self._offered = entries[0] if entries else None
        self.panel.set_recovery_banner(
            {"message": self._offered.message} if self._offered else None
        )

    def restore_recovery(self) -> None:
        """Load the offered recovery snapshot as an unsaved, untitled design."""
        info = self._offered
        if info is None or not self.window.files.confirm_discard_changes():
            return
        from optiland_gui.services.recovery import restore_into

        try:
            restore_into(self.window.connector, info)
        except Exception as exc:  # corrupt payload: keep the file
            logger.debug("Recovery file unusable.", exc_info=True)
            logger.warning("Could not restore %s: %s", info.path, exc)
            self.panel.set_recovery_banner(None)
            return
        self.recovery.remove(info.path)
        self.recovery.scan()
        self._to_design()

    def discard_recovery(self) -> None:
        """Delete the offered recovery snapshot."""
        if self._offered is not None:
            self.recovery.remove(self._offered.path)
        self._offered = None
        self.panel.set_recovery_banner(None)
        self.recovery.scan()

    # -- recents -------------------------------------------------------
    def record_current_file(self) -> None:
        """Add the current file to the recent list (after a load)."""
        path = self.window.connector.get_current_filepath()
        if path and os.path.splitext(path)[1].lower() == ".json":
            self.recents.add(path)

    def after_save(self, path: str) -> None:
        """Record *path* and render a fresh thumbnail for it.

        Args:
            path: The file that was just saved.
        """
        if self.window.connector.get_current_filepath() != path:
            return  # the save failed
        self.recents.add(path)
        from optiland_gui.theme.engine import current_theme

        engine = current_theme()
        self.panel.refresh_thumbnail(path, engine.mode, engine.palette)

    def fill_recent_menu(self) -> None:
        """Rebuild *File > Open recent* from the list."""
        menu = self.recent_menu
        if menu is None:
            return
        menu.clear()
        entries = self.recents.entries()
        for entry in entries:
            action = menu.addAction(os.path.basename(entry.path))
            action.setToolTip(entry.path)
            action.triggered.connect(lambda _=False, p=entry.path: self.open_path(p))
        if entries:
            menu.addSeparator()
            menu.addAction("Clear list").triggered.connect(self.recents.clear)
        menu.setEnabled(bool(entries))
        menu.setToolTip("" if entries else "No recent files yet")

    # -- launch --------------------------------------------------------
    def launch_workspace(self) -> str | None:
        """Return the workspace to open at start-up, or ``None`` for the default.

        Home when *Show Home on launch* is on; otherwise the workspace that was
        open at the last exit (if it still exists).
        """
        if prefs.preferences().get("layout/show_home_on_launch"):
            return "home"
        last = QSettings(ORGANIZATION_NAME, APPLICATION_NAME).value(
            LAST_WORKSPACE_KEY, ""
        )
        workspaces = self.window.panel_manager.workspaces
        return last if last in workspaces and last != "home" else None
