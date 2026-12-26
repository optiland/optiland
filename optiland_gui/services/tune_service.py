"""The tuning session: pinned parameters, holds, live frames and commits."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from optiland_gui.services import tune_model as model
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.surface_parameters import free_descriptors
from optiland_gui.services.tune_frames import TuneFrames
from optiland_gui.services.tune_session import (
    TuneStart,
    follow_lens,
    is_same,
    make_knob,
    read_value,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.surface_parameters import ParameterDescriptor
    from optiland_gui.services.tune_session import Knob

#: A slider that rests this long gets a complete frame.
SETTLE_MS = 250


class TuneService(QObject):
    """Moves pinned parameters of the open lens and shows the effect.

    While a slider moves, the lens does not change: the calculation process
    applies the values to a copy and returns a frame. :meth:`commit` then
    applies the same edit to the lens as one undo step.

    The session remembers the lens it started from. Undo and redo within the
    session keep it; any other edit makes the edited lens the new start.

    Attributes:
        frames: The calculated frames.

    Signals:
        knobsChanged: A parameter was added or removed, or its range changed.
        valuesChanged: Values changed.
        holdsChanged: :attr:`holds` or :attr:`paused` changed.
        previewMoved: Layouts of the lens being tuned and of the starting lens.
        previewDropped: The values were given back; show the lens again.
        previewCommitted: The previewed lens is now the open lens.
    """

    knobsChanged = Signal()
    valuesChanged = Signal()
    holdsChanged = Signal()
    previewMoved = Signal(object, object)
    previewDropped = Signal()
    previewCommitted = Signal()

    def __init__(
        self,
        connector: OptilandConnector,
        spec_provider: Callable[[], dict[str, Any] | None] = lambda: None,
        parent: QObject | None = None,
    ) -> None:
        """Connect to the document and the optimizer.

        Args:
            connector: Application connector owning them.
            spec_provider: Returns the lens requirements as JSON data, or None.
            parent: Optional Qt parent object.
        """
        super().__init__(parent)
        self._connector = connector
        self._document = connector.document
        self._knobs: list[Knob] = []
        self._holds = model.Holds()
        self._wants: dict[str, Any] = {"focus": True, "efl": False, "efl_row": None}
        self._active = False
        self._paused = False
        self._committing = False
        self._surface_count = 0
        self._start = TuneStart()

        self.frames = TuneFrames(connector, self._edit, spec_provider, self)
        self.frames.arrived.connect(self._show_preview)
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._refresh_frame)

        connector.document_state.committed.connect(self._on_document_committed)
        self._document.surfacesRemapped.connect(self._on_surfaces_remapped)
        optimizer = connector.optimization_service
        for signal in (optimizer.stateChanged, optimizer.completed, optimizer.failed):
            signal.connect(self._on_optimizer_changed)

    # -- what the panel shows --------------------------------------------

    @property
    def knobs(self) -> tuple[Knob, ...]:
        """The pinned parameters."""
        return tuple(self._knobs)

    @property
    def holds(self) -> model.Holds:
        """What is kept while tuning."""
        return self._holds

    @property
    def paused(self) -> bool:
        """Whether an optimization runs, so that nothing can be tuned."""
        return self._paused

    @property
    def is_moving(self) -> bool:
        """Whether a slider is away from the value of the open lens."""
        return bool(self._moved())

    @property
    def is_changed(self) -> bool:
        """Whether tuning has changed the lens since the start."""
        return self._start.is_changed(self._document.optic)

    def choices(self, row: int) -> list[ParameterDescriptor]:
        """Return the parameters of a surface that can still be added.

        Args:
            row: Surface index.
        """
        if len(self._knobs) >= model.MAX_KNOBS:
            return []
        pinned = {(knob.row, knob.key) for knob in self._knobs}
        items = model.tunable_parameters(self._document.optic, row)
        return [item for item in items if (row, item.key) not in pinned]

    # -- choosing what to tune --------------------------------------------

    def add(self, row: int, key: str) -> bool:
        """Pin a parameter.

        Args:
            row: Surface index.
            key: Key of the parameter within the surface.

        Returns:
            Whether it was added. It is not if it is pinned already, a pickup or
            solve controls it, or six parameters are pinned.
        """
        item = next((i for i in self.choices(row) if i.key == key), None)
        if item is None:
            return False
        if not self._knobs:
            self._mark_start()
        variables = self._connector.get_optimization_variables()
        self._knobs.append(
            make_knob(self._document.optic, item, self._start, variables)
        )
        self._sync_holds()
        self.knobsChanged.emit()
        self._refresh_frame()
        return True

    def add_free_variables(self) -> int:
        """Pin the parameters that are free for optimization.

        Returns:
            How many were added.
        """
        variables = self._connector.get_optimization_variables()
        free = free_descriptors(self._document.optic, variables)
        return sum(self.add(row, key) for row, key in sorted(free))

    def remove(self, index: int) -> None:
        """Unpin a parameter; its value stays.

        Args:
            index: Position in :attr:`knobs`.
        """
        self.cancel()
        del self._knobs[index]
        self._after_removal()

    def clear(self) -> None:
        """Unpin everything; the values stay."""
        self.cancel()
        self._knobs.clear()
        self._after_removal()

    def _after_removal(self) -> None:
        if not self._knobs:
            self._forget_session()
        self._sync_holds()
        self.knobsChanged.emit()

    def set_hold_focus(self, hold: bool) -> None:
        """Choose whether the image surface follows the focus."""
        self._set_wants(focus=hold)

    def set_hold_efl(self, hold: bool) -> None:
        """Choose whether the focal length is kept."""
        self._set_wants(efl=hold)

    def set_efl_row(self, row: int) -> None:
        """Choose the surface whose radius keeps the focal length."""
        self._set_wants(efl_row=row)

    def _set_wants(self, **wants: Any) -> None:
        self._wants.update(wants)
        self._sync_holds()
        if self.is_moving:
            self._refresh_frame()

    # -- tuning -------------------------------------------------------------

    def set_value(self, index: int, value: float) -> None:
        """Move a parameter without changing the lens.

        Args:
            index: Position in :attr:`knobs`.
            value: The new value.
        """
        if self._paused or value == self._knobs[index].value:
            return
        self._knobs[index] = replace(self._knobs[index], value=value)
        self.valuesChanged.emit()
        self._refresh_frame(complete=False)
        self._settle.start()

    def commit(self) -> bool:
        """Apply the values to the lens as one undo step.

        Returns:
            Whether the lens changed. Impossible values are given back, and
            the frames' ``error`` says why.
        """
        if self._paused or not self.is_moving:
            self.cancel()
            return False
        if self._apply(self._edit()):
            return True
        error = self.frames.error
        self._give_back()
        self.frames.set_error(error)
        return False

    def cancel(self) -> None:
        """Give back values that were not committed."""
        if self.is_moving:
            self._give_back()

    def back_to_start(self) -> bool:
        """Return to the starting lens as one undo step.

        Returns:
            Whether the lens changed.
        """
        self.cancel()
        if self._paused or not self.is_changed:
            return False
        return self._apply(model.TuneEdit(self._start.values))

    def set_start(self) -> None:
        """Make the open lens the starting lens."""
        self.cancel()
        self._mark_start()

    def set_active(self, active: bool) -> None:
        """Calculate only while the panel is shown.

        Args:
            active: Whether the panel is visible.
        """
        self._active = active
        self._refresh_frame()

    def _moved(self) -> list[Knob]:
        optic = self._document.optic
        return [
            knob
            for knob in self._knobs
            if not is_same(read_value(optic, knob.row, knob.key), knob.value)
        ]

    def _edit(self) -> model.TuneEdit:
        return self._holds.edit(tuple((k.row, k.key, k.value) for k in self._moved()))

    def _apply(self, edit: model.TuneEdit) -> bool:
        optic = self._document.optic
        try:
            # A trial first, so that a failure cannot leave the lens half edited.
            adjusted = model.apply_edit(copy.deepcopy(optic), edit)
        except model.LENS_ERRORS as error:
            self.frames.set_error(str(error))
            return False
        changes = (*edit.values, *adjusted)
        self._start.before_edit(optic, [(row, key) for row, key, _ in changes])
        before = self._document.capture()
        self._committing = True
        try:
            model.apply_edit(optic, edit)
            self._document.commit(before)
        finally:
            self._committing = False
        self._start.after_edit(self._document.capture())
        self._lens_changed()
        self.previewCommitted.emit()
        return True

    def _give_back(self) -> None:
        """Set the sliders to the values of the open lens."""
        self._settle.stop()
        self.frames.drop()
        self.frames.set_error("")
        self._refresh_knobs(rescale=False)
        self.previewDropped.emit()
        self._refresh_frame()

    # -- session --------------------------------------------------------------

    def _mark_start(self) -> None:
        self._start = TuneStart(self._document.capture())
        self.frames.restart(OpticSnapshot.capture(self._document.optic))
        self._lens_changed()

    def _forget_session(self) -> None:
        self._settle.stop()
        self._start = TuneStart()
        self.frames.restart(None)

    def _lens_changed(self) -> None:
        """Read everything that depends on the open lens again."""
        self._settle.stop()
        self._surface_count = self._document.optic.surfaces.num_surfaces
        self.frames.set_lens(OpticSnapshot.capture(self._document.optic))
        self._refresh_knobs()
        self._sync_holds()
        self._refresh_frame()

    def _refresh_knobs(self, rescale: bool = True) -> None:
        """Take the values of the open lens."""
        old = self._knobs
        self._knobs = follow_lens(
            self._document.optic,
            old,
            self._start,
            self._connector.get_optimization_variables(),
            rescale=rescale,
        )
        if [knob.identity for knob in old] != [knob.identity for knob in self._knobs]:
            self.knobsChanged.emit()
        self.valuesChanged.emit()

    def _sync_holds(self) -> None:
        tuned = {(knob.row, knob.key) for knob in self._knobs}
        self._holds = model.find_holds(self._document.optic, tuned, **self._wants)
        self.holdsChanged.emit()

    # -- document and optimizer --------------------------------------------------

    @Slot(object)
    def _on_document_committed(self, change: Any) -> None:
        if self._committing or not self._knobs or not change.affects_optics:
            return
        self.previewDropped.emit()
        history = self._document.undo_stack
        opened = not history.can_undo() and not history.can_redo()
        # Undoing an insertion does not say where the surfaces went.
        count = self._document.optic.surfaces.num_surfaces
        if opened or count != self._surface_count:
            self._knobs.clear()
            self._after_removal()
            return
        if self._start.knows(self._document.capture()):
            self._lens_changed()
        else:
            self._mark_start()
        if not self._knobs:
            self._after_removal()

    @Slot(object)
    def _on_surfaces_remapped(self, mapping: dict[int, int | None]) -> None:
        rows = [(knob, mapping.get(knob.row, knob.row)) for knob in self._knobs]
        self._knobs = [replace(knob, row=row) for knob, row in rows if row is not None]
        efl_row = self._wants["efl_row"]
        self._wants["efl_row"] = mapping.get(efl_row, efl_row)
        self._surface_count = self._document.optic.surfaces.num_surfaces
        if self._knobs:
            self.knobsChanged.emit()
        elif rows:
            self._after_removal()

    @Slot()
    def _on_optimizer_changed(self, *_: object) -> None:
        paused = self._connector.is_optimization_running()
        if paused == self._paused:
            return
        self.cancel()
        self._paused = paused
        self.holdsChanged.emit()
        self._refresh_frame()

    # -- frames --------------------------------------------------------------------

    @Slot()
    def _refresh_frame(self, complete: bool = True) -> None:
        if self._active and self._knobs and not self._paused:
            self.frames.want(complete)

    @Slot()
    def _show_preview(self) -> None:
        if self.is_moving:
            frames = self.frames
            self.previewMoved.emit(frames.current["scene"], frames.start["scene"])
