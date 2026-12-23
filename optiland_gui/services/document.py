"""The open lens document: the optic, its history and its change signals.

Services and panels edit the lens through this object. It joins three parts that
know nothing of each other: :class:`DocumentState` (which results are still
valid), :class:`UndoRedoManager` (the undo and redo stacks) and
:class:`GuiStateRegistry` (the optimization and tolerancing setup saved with a
lens).
"""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal

from optiland.optic import Optic
from optiland_gui.services.calculation_jobs import DocumentState
from optiland_gui.services.gui_state import GuiStateRegistry
from optiland_gui.services.history_service import wrap_history_state
from optiland_gui.services.model_initialization import (
    create_default_structure,
    ensure_valid_structure,
)
from optiland_gui.undo_redo_manager import UndoRedoManager

if TYPE_CHECKING:
    from collections.abc import Iterable
    from contextlib import AbstractContextManager


class Document(QObject):
    """Owns the optic, the history, the dirty flag and the change signals.

    To edit the lens as one undo step, take ``before = document.capture()``,
    change ``document.optic``, then call :meth:`commit`.

    Args:
        parent: Optional Qt parent.

    Attributes:
        optic: The open lens. After replacing it, call
            ``notify_change("replacement")``.
        published_optic: The optic that listeners were last told about.
        state: Revision tokens and classified change notifications.
        undo_stack: The undo and redo stacks.
        gui_state: The setup of the panels that is saved with the lens.
    """

    opticLoaded = Signal()
    opticChanged = Signal()
    modifiedStateChanged = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.state = DocumentState(self)
        self.gui_state = GuiStateRegistry()
        self.undo_stack = UndoRedoManager(
            self,
            wrap_state=lambda state: wrap_history_state(
                state, self.gui_state.capture()
            ),
        )
        self.optic = Optic("Default System")
        self.initialize(self.optic, blank=True)
        self.published_optic: Optic | None = None
        self._publishing_change = False
        self._is_modified = False
        self._saved_undo_depth = 0

    # ------------------------------------------------------------------
    # Change notifications
    # ------------------------------------------------------------------

    def notify_change(
        self,
        category: str = "optical",
        *,
        surface_indices: Iterable[int] = (),
        columns: Iterable[int] = (),
    ) -> None:
        """Publish a classified change, then emit the public signals.

        Args:
            category: One of ``document_changes.CHANGE_CATEGORIES``. A replaced
                optic is always published as ``"replacement"``.
            surface_indices: The surfaces that changed; empty means all.
            columns: The lens table columns that changed; empty means all.
        """
        if self.published_optic is not self.optic:
            category = "replacement"
        self.published_optic = self.optic
        if category == "optical" and (self.optic.pickups or self.optic.solves):
            # Generic pickups and solves can modify other rows or system inputs.
            # Retain a conservative global scope until their dependency graph
            # can prove a smaller affected set.
            surface_indices, columns = (), ()
        self.state.record(category, surface_indices=surface_indices, columns=columns)
        signals = (
            (self.opticLoaded, self.opticChanged)
            if category == "replacement"
            else (self.opticChanged,)
        )
        for signal in signals:
            # The facade's first listener consumes this flag before public
            # listeners run. A listener's reentrant external emit is a new edit.
            self._publishing_change = True
            try:
                signal.emit()
            finally:
                self._publishing_change = False

    def on_facade_loaded(self) -> None:
        """Record a replacement if ``opticLoaded`` was emitted from outside."""
        if self._publishing_change:
            self._publishing_change = False
            return
        self.published_optic = self.optic
        self.state.replace()

    def on_facade_changed(self) -> None:
        """Record an edit if ``opticChanged`` was emitted from outside."""
        if self._publishing_change:
            self._publishing_change = False
            return
        if self.published_optic is not self.optic:
            self.published_optic = self.optic
            self.state.replace()
        else:
            self.state.change()

    def transaction(self, *, replacement: bool = False) -> AbstractContextManager[None]:
        """Coalesce notifications for an atomic edit or prepared replacement.

        Args:
            replacement: Whether the block replaces the optic.
        """
        return self.state.transaction(replacement=replacement)

    # ------------------------------------------------------------------
    # Dirty flag
    # ------------------------------------------------------------------

    def is_modified(self) -> bool:
        """Return whether the design changed since the last save or load."""
        return self._is_modified

    def set_modified(self, modified: bool) -> None:
        """Set the modified flag and emit ``modifiedStateChanged`` if changed.

        Args:
            modified: New modified state.
        """
        if not modified:
            self._saved_undo_depth = self.undo_stack.depth
        if self._is_modified != modified:
            self._is_modified = modified
            self.modifiedStateChanged.emit(self._is_modified)

    def edits_since_save(self) -> int:
        """Return how many edits happened since the last save, load or new.

        Counted from the undo stack, so it is a lower bound after undo steps;
        a modified document always reports at least 1.

        Returns:
            The edit count (0 for a clean document).
        """
        if not self._is_modified:
            return 0
        return max(1, self.undo_stack.depth - self._saved_undo_depth)

    # ------------------------------------------------------------------
    # Optic state
    # ------------------------------------------------------------------

    def initialize(self, optic: Optic, *, blank: bool = False) -> None:
        """Bring an optic that is not yet open into a state the GUI can show.

        Args:
            optic: The optic to initialise.
            blank: If ``True``, a fresh 3-surface structure is created;
                otherwise the existing structure is validated.
        """
        if blank:
            create_default_structure(optic)
        else:
            ensure_valid_structure(optic)
        optic.updater.update()

    def capture(self) -> dict:
        """Capture an owned prescription without normalization or optical solves.

        Returns:
            A dict representation of the current optic.
        """
        # The undo state must not alias mutable arrays in the current optic.
        # This transports our own serializer output, never an external pickle.
        return pickle.loads(pickle.dumps(self.optic.to_dict(), protocol=5))
