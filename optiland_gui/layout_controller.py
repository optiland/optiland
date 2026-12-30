"""Named window layouts: save, restore, rename and delete."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtWidgets import QInputDialog

from .layout_store import LayoutStore, clean_layout_name
from .palette_commands import register_workspace_commands

if TYPE_CHECKING:
    from .layout_store import StoredLayout
    from .main_window import MainWindow

# The log handler shows the logger name in its toast: keep the window's.
logger = logging.getLogger("optiland_gui.main_window")

# Bump when the dock arrangement changes incompatibly; saved workspace slots
# from other versions are then ignored instead of restored.
LAYOUT_VERSION = 3


def _stored_layout_problem(
    name: str, stored: StoredLayout | None
) -> tuple[str, str] | None:
    """Return why a layout cannot be restored, as message and severity.

    Args:
        name: Layout name, for the message.
        stored: The layout read from the store.
    """
    if stored is None:
        return f"No saved layout for {name}.", "info"
    # Layouts saved before versioning have no version and stay restorable.
    if stored.version not in (None, LAYOUT_VERSION):
        # Dock arrangements from older releases no longer match the
        # current panels; ignore them rather than restore a broken layout.
        return (
            f"{name} was saved with an older layout and was skipped. "
            "Save it again to keep your arrangement.",
            "info",
        )
    if not (
        isinstance(stored.geometry, QByteArray)
        and isinstance(stored.state, QByteArray)
        and (
            stored.terminal_state is None
            or isinstance(stored.terminal_state, QByteArray)
        )
    ):
        return f"Invalid layout data for {name}.", "warning"
    return None


class LayoutController:
    """Saves and restores the window's dock arrangement under a name.

    Two of the names are the workspace slots of the View menu; the settings
    remember which layout each slot stands for.

    Args:
        window: The main window.
    """

    def __init__(self, window: MainWindow) -> None:
        self._window = window
        self._store: LayoutStore | None = None

    @property
    def store(self) -> LayoutStore:
        """The named-layout store backed by the window's settings."""
        if self._store is None:
            self._store = LayoutStore(self._window.settings)
            self._store.migrate_legacy_slots(LAYOUT_VERSION)
        return self._store

    def slot_name(self, slot_number: int) -> str:
        """Return the name of the layout a workspace slot stands for.

        Args:
            slot_number: 1 or 2.
        """
        return self._window.settings.value(
            f"Layouts/Config{slot_number}Name", f"Workspace {slot_number}", type=str
        )

    def _refresh_actions(self) -> None:
        """Show the current slot names in the menus and the command palette."""
        self._window.action_manager.update_layout_actions()
        for slot, menu in getattr(self._window, "workspace_slot_menus", {}).items():
            name = self.slot_name(slot).replace("&", "&&")
            menu.setTitle(f"&{slot}: {name}")
        if getattr(self._window, "command_registry", None) is not None:
            register_workspace_commands(self._window)

    def named_layout_names(self) -> list[str]:
        """Return the names of the saved layouts."""
        return self.store.names()

    def save_named_layout(self, name: str) -> bool:
        """Save the current window and script-dock layout under *name*.

        Args:
            name: Layout name; an existing layout of that name is replaced.

        Returns:
            ``True`` if the layout was saved.
        """
        name = clean_layout_name(name)
        if not name:
            return False
        self.store.write(
            name,
            self._window.saveGeometry(),
            self._window.saveState(),
            self._window.panel_manager.python_terminal.dock_area.saveState(),
            LAYOUT_VERSION,
        )
        self._refresh_actions()
        if self._window.toast_manager:
            self._window.toast_manager.notify(f"Layout saved \u2014 {name}", "success")
        return True

    def prompt_save_named_layout(self) -> None:
        """Ask for a name and save the current layout under it."""
        name, accepted = QInputDialog.getText(
            self._window, "Save Layout", "Name for this layout:"
        )
        if accepted and name.strip():
            self.save_named_layout(name)

    def load_named_layout(self, name: str) -> bool:
        """Restore the layout saved as *name*, rolling back a failed restore.

        Args:
            name: Layout name.

        Returns:
            ``True`` if the layout was restored.
        """
        stored = self.store.read(name)
        problem = _stored_layout_problem(name, stored)
        if problem is not None:
            if self._window.toast_manager:
                self._window.toast_manager.notify(*problem)
            return False
        updates_enabled = self._window.updatesEnabled()
        self._window.setUpdatesEnabled(False)
        try:
            if not self._apply_stored_layout(stored):
                logger.warning("Failed to restore layout %r.", name)
                if self._window.toast_manager:
                    self._window.toast_manager.notify(
                        f"Could not restore {name}; the current workspace was kept.",
                        "warning",
                    )
                return False
            self._window.panel_manager.adopt_new_docks(stored.state)
            # A layout saved on a larger monitor must not leave the
            # window taller or wider than this screen.
            self._window.fit_to_screen()
            if self._window.toast_manager:
                self._window.toast_manager.notify(
                    f"Workspace restored \u2014 {name}", "success"
                )
            return True
        finally:
            self._window.setUpdatesEnabled(updates_enabled)

    def _apply_stored_layout(self, stored: StoredLayout) -> bool:
        """Apply a layout; put the current one back if Qt rejects a part of it."""
        terminal = self._window.panel_manager.python_terminal.dock_area
        previous_geometry, previous_state = (
            self._window.saveGeometry(),
            self._window.saveState(),
        )
        previous_rectangle = self._window.geometry()
        previous_window_state = self._window.windowState()
        previous_normal_rectangle = self._window.normalGeometry()
        previous_terminal = terminal.saveState()
        restored = self._window.restoreGeometry(
            stored.geometry
        ) and self._window.restoreState(stored.state)
        if restored and stored.terminal_state is not None:
            restored = terminal.restoreState(stored.terminal_state)
        if restored:
            return True
        self._window.restoreGeometry(previous_geometry)
        self._window.restoreState(previous_state)
        terminal.restoreState(previous_terminal)
        # Retain the active state and the user's original normal
        # rectangle; restoreGeometry can clamp that rectangle.
        if previous_window_state & (Qt.WindowMaximized | Qt.WindowFullScreen):
            self._window.setWindowState(Qt.WindowNoState)
            self._window.setGeometry(previous_normal_rectangle)
            self._window.setWindowState(previous_window_state)
        else:
            self._window.setGeometry(previous_rectangle)
        return False

    def prompt_rename_named_layout(self, name: str) -> None:
        """Ask for a new name for the layout *name* and rename it."""
        new, accepted = QInputDialog.getText(
            self._window, "Rename Layout", f"New name for {name}:", text=name
        )
        if accepted:
            self.rename_named_layout(name, new)

    def rename_named_layout(self, old: str, new: str) -> bool:
        """Rename a saved layout (and the legacy slot name that points at it).

        Args:
            old: Existing layout name.
            new: New name; must be non-empty and unused.

        Returns:
            ``True`` if the layout was renamed.
        """
        new = clean_layout_name(new)
        if not new or not self.store.rename(old, new):
            return False
        for slot in (1, 2):
            if self.slot_name(slot) == old:
                self._window.settings.setValue(f"Layouts/Config{slot}Name", new)
        self._refresh_actions()
        return True

    def delete_named_layout(self, name: str) -> None:
        """Delete the saved layout *name*."""
        self.store.delete(name)
        self._refresh_actions()

    def rename_layout_slot(self, slot_number: int) -> None:
        """Rename one of the two original workspace layouts."""
        if slot_number not in (1, 2):
            raise ValueError(f"Unknown workspace slot: {slot_number}")
        old = self.slot_name(slot_number)
        name, accepted = QInputDialog.getText(
            self._window,
            "Rename Workspace",
            f"Name for workspace {slot_number}:",
            text=old,
        )
        name = clean_layout_name(name) if accepted else ""
        if name:
            self._window.settings.setValue(f"Layouts/Config{slot_number}Name", name)
            self.store.rename(old, name)
            self._refresh_actions()

    def save_named_layout_slot(self, slot_number: int) -> None:
        """Save to a specific workspace without changing the alternating save slot."""
        if slot_number not in (1, 2):
            raise ValueError(f"Unknown workspace slot: {slot_number}")
        self.save_named_layout(self.slot_name(slot_number))

    def save_layout_slot(self) -> None:
        """Save to the alternating workspace slot and advance it."""
        target_slot = self._window.next_save_slot_index
        self.save_named_layout_slot(target_slot)
        self._window.next_save_slot_index = 2 if target_slot == 1 else 1
        self._window.settings.setValue(
            "Layouts/NextSaveSlot", self._window.next_save_slot_index
        )
        self._refresh_actions()
        logger.debug(
            "Layout saved to slot %d. Next save will be slot %d.",
            target_slot,
            self._window.next_save_slot_index,
        )

    def load_layout_slot(self, slot_number: int) -> bool:
        """Restore the layout the legacy workspace slot now stands for."""
        if slot_number not in (1, 2):
            raise ValueError(f"Unknown workspace slot: {slot_number}")
        return self.load_named_layout(self.slot_name(slot_number))
