"""The open lens document: the optic, its history and its change signals.

Services and panels edit the lens through this object. It joins three parts that
know nothing of each other: :class:`DocumentState` (which results are still
valid), :class:`UndoRedoManager` (the undo and redo stacks) and
:class:`GuiStateRegistry` (the optimization and tolerancing setup saved with a
lens).
"""

from __future__ import annotations

import logging
import pickle
from contextlib import contextmanager
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal

from optiland.optic import Optic
from optiland_gui.services.calculation_jobs import DocumentState
from optiland_gui.services.document_changes import OPTICAL_CATEGORIES
from optiland_gui.services.gui_state import GuiStateRegistry
from optiland_gui.services.history_service import (
    same_state,
    split_history_state,
    wrap_history_state,
)
from optiland_gui.services.link_solver import can_settle, settle
from optiland_gui.services.model_initialization import (
    create_default_structure,
    initialize_loaded_optic,
)
from optiland_gui.services.surface_links import LinkError
from optiland_gui.undo_redo_manager import UndoRedoManager

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from contextlib import AbstractContextManager

logger = logging.getLogger(__name__)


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
        kept_on_undo: By section of ``gui_state``, a function that returns the
            entries that are preferences, so undo and redo leave them alone.
    """

    # Panels listen to the connector's signals of the same name: these two do not
    # fire when a script emits on the connector.
    opticLoaded = Signal()
    opticChanged = Signal()
    modifiedStateChanged = Signal(bool)
    #: ``{old surface number: new number, or None if deleted}``; unchanged
    #: surfaces are absent.
    surfacesRemapped = Signal(object)
    #: The same mapping, and descriptions of the setup entries it removed.
    setupRemoved = Signal(object, list)
    #: Why an edit was taken back: the pickups and solves cannot follow it.
    linksFailed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.state = DocumentState(self)
        self.gui_state = GuiStateRegistry()
        self.kept_on_undo: dict[str, Callable[[], dict]] = {}
        self._gui_edit_depth = 0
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
            optic.updater.update()
            # New lenses fill the real stop. Opened files keep their own setting.
            optic.ray_tracer.set_aiming("robust")
        else:
            initialize_loaded_optic(optic)

    def capture(self) -> dict:
        """Capture an owned prescription without normalization or optical solves.

        Returns:
            A dict representation of the current optic.
        """
        # The undo state must not alias mutable arrays in the current optic.
        # This transports our own serializer output, never an external pickle.
        return pickle.loads(pickle.dumps(self.optic.to_dict(), protocol=5))

    def restore(self, state: dict) -> None:
        """Replace the optic by a captured one, without a history step.

        Args:
            state: A dict returned by :meth:`capture`, or a history entry.
        """
        optic_state, gui = split_history_state(state)
        self.optic = self._rebuild(optic_state)
        self.notify_change("replacement")
        self._restore_setup(gui)

    def _rebuild(self, optic_state: dict) -> Optic:
        """Return a new, initialised optic; the open one is not touched."""
        candidate = Optic.from_dict(optic_state)
        self.initialize(candidate)
        return candidate

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def commit(
        self,
        before: dict,
        category: str = "optical",
        *,
        surface_indices: Iterable[int] = (),
        columns: Iterable[int] = (),
        remap: dict[int, int | None] | None = None,
    ) -> None:
        """Record a finished edit of the optic as one undo step and publish it.

        Args:
            before: The state from :meth:`capture` before the edit.
            category: See :meth:`notify_change`.
            surface_indices: See :meth:`notify_change`.
            columns: See :meth:`notify_change`.
            remap: See :meth:`remap_surfaces`.

        Raises:
            LinkError: If the pickups and solves of the lens cannot follow the
                edit. The lens is then back in the state ``before``.
        """
        self._update_links(before, category)
        self.undo_stack.add_state(before)
        self.set_modified(True)
        self.remap_surfaces(remap)
        self.notify_change(category, surface_indices=surface_indices, columns=columns)

    def _update_links(self, before: dict, category: str) -> None:
        """Bring linked values up to date with an edit, or take the edit back.

        Many edits (an aperture or a field, for example) do not run the updater,
        and one update is not enough for links that depend on each other.
        """
        if category not in OPTICAL_CATEGORIES:
            return
        try:
            settle(self.optic)
        except LinkError as error:
            if category == "replacement" or not can_settle(
                split_history_state(before)[0]
            ):
                # A lens can arrive with links that do not work. It has to stay
                # editable, or nobody could repair it.
                logger.warning("Links that do not work: %s", error)
                return
            self.restore(before)
            self.linksFailed.emit(str(error))
            raise

    def undo(self) -> None:
        """Revert to the previous design state."""
        self._step("undo")

    def redo(self) -> None:
        """Re-apply the next design state."""
        self._step("redo")

    def _step(self, direction: str) -> None:
        entry = self.undo_stack.peek(direction)
        if entry is None:
            return
        current = self.capture()
        if self.is_setup_step(entry, current):
            self.apply_setup_step(direction, current)
            return
        candidate = self._rebuild(split_history_state(entry)[0])
        self.adopt_step(direction, current, candidate)

    @staticmethod
    def is_setup_step(entry: dict, current: dict) -> bool:
        """Whether a history entry changes only the GUI setup, not the lens.

        Args:
            entry: A history entry.
            current: The state of the open optic.
        """
        optic_state, gui = split_history_state(entry)
        return gui is not None and same_state(optic_state, current)

    def adopt_step(self, direction: str, current: dict, candidate: Optic) -> None:
        """Move the history one step and open the optic prepared for it.

        Args:
            direction: ``"undo"`` or ``"redo"``.
            current: The state of the open optic.
            candidate: The initialised optic of the step.
        """
        # No signal dispatch or event processing occurs between the stack move
        # and the model assignment.
        entry = self.undo_stack.move(direction, current, notify=False)
        self.optic = candidate
        self.notify_change("replacement")
        self._restore_setup(split_history_state(entry)[1])
        self.set_modified(True)
        self.undo_stack.emit_availability()

    def apply_setup_step(self, direction: str, current: dict) -> None:
        """Apply a history step for which :meth:`is_setup_step` holds.

        Args:
            direction: ``"undo"`` or ``"redo"``.
            current: The state of the open optic.
        """
        entry = self.undo_stack.move(direction, current, notify=False)
        self._restore_setup(split_history_state(entry)[1])
        self._record_setup_edit()
        self.undo_stack.emit_availability()

    # ------------------------------------------------------------------
    # GUI setup saved with the lens
    # ------------------------------------------------------------------

    @contextmanager
    def gui_state_edit(self, label: str) -> Iterator[None]:
        """Make the GUI-state changes of the block one undo step.

        The document is marked modified, but optical calculations stay valid.
        Nested blocks join the outer step. A block that changes nothing records
        nothing, and one that raises is rolled back.

        Args:
            label: What the edit does.
        """
        if self._gui_edit_depth:
            yield
            return
        before = self.gui_state.capture()
        optic_state = self.capture()
        self._gui_edit_depth += 1
        try:
            yield
        except Exception:
            self._restore_setup(before)
            raise
        finally:
            self._gui_edit_depth -= 1
        if same_state(before, self.gui_state.capture()):
            return
        logger.debug("GUI state edit: %s", label)
        self.undo_stack.add_state({"optic": optic_state, "gui": before})
        self._record_setup_edit()

    def remap_surfaces(self, mapping: dict[int, int | None] | None) -> None:
        """Make the GUI setup follow inserted, deleted or moved surfaces.

        Call after recording the structural edit in the history, so that one
        undo restores both.

        Args:
            mapping: Old surface number to new number, or None if deleted.
        """
        if not mapping:
            return
        removals = self.gui_state.remap_surfaces(mapping)
        self.surfacesRemapped.emit(mapping)
        if removals:
            self.setupRemoved.emit(mapping, removals)

    def _restore_setup(self, gui: dict | None) -> None:
        """Restore the GUI setup of a history entry; None leaves it alone."""
        if gui is None:
            return
        for name, kept in self.kept_on_undo.items():
            if name in gui:
                gui = {**gui, name: {**gui[name], **kept()}}
        for warning in self.gui_state.restore(gui):
            logger.warning("History: %s", warning)

    def _record_setup_edit(self) -> None:
        self.set_modified(True)
        self.state.record("gui")
