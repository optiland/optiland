"""Service behind the Materials workspace.

P0 interface: signals and method signatures are frozen here; W2 owns the
implementation. See ``SPEC_materials_GUI_20261214.md`` sections 7 and 9-10.

Integration facts recorded in P0 (use these, do not re-discover):

* GUI state: implement the ``GuiStateSection`` protocol
  (``optiland_gui.services.gui_state``) with ``name = "materials"`` and
  register through ``connector.gui_state.register(self)`` in ``__init__``,
  as ``TolerancingService`` does. Undoable GUI-state edits run inside
  ``with connector.gui_state_edit(label):``.
* Optic edits as one undo step: ``old = connector._capture_optic_state()``,
  mutate ``connector._optic``, ``connector._optic.updater.update()``, then
  ``connector._undo_redo_manager.add_state(old)``,
  ``connector.set_modified(True)`` and
  ``connector.notify_change("optical", surface_indices=(...))``, inside
  ``with connector.change_transaction():`` (pattern of
  ``SurfaceService.set_surface_data``).
* Document changes: ``connector.document_state.changed`` (token) and
  ``.committed`` (change); ``connector.document_state.token`` is the
  generation used for latest-wins checks.
* Selection: ``SurfaceInteractionState`` (``panel_manager.surface_interaction``)
  with ``changed`` signal, ``selected_surfaces``, ``index_of(surface)`` and
  ``set_selected_indices(indices)``. The Lens Editor and Surface Inspector
  share it, so selection sync is through this object only.
* Background work: ``connector.calculation_jobs.submit(target,
  "module:function", OpticSnapshot.capture(optic), params, context=key)``,
  listen to ``jobs.finished``/``progress``, check ``jobs.is_current(request)``
  and the context key (pattern: ``OperandPreviews``). Cancel with
  ``jobs.cancel_target(target)``.
* Optimization variables: ``connector.add_optimization_variable(dict)``,
  ``get_optimization_variables()``, ``set_optimization_variable(i, dict)``,
  ``remove_optimization_variable(i)`` (each already one GUI-state undo step;
  nest them in one ``gui_state_edit`` for a single entry). Variable dicts:
  ``{"type": "index"|"abbe"|"material", "surface_number": k, ...}``;
  ``"material"`` takes ``"glass_selection": [names]``.
* Save/load: ``FileService.save`` writes ``data["gui"] =
  connector.gui_state.capture()``; ``load`` reads ``data.get("gui")``
  before the optic is restored (``file_service.py`` ``load``/``_restore_gui``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Signal

if TYPE_CHECKING:
    from optiland_gui.services.materials_model import (
        Compensation,
        DesignGlassRow,
        FinderRequest,
        GlassRef,
        Palette,
        PreviewRequest,
        VaryMode,
    )


class MaterialsService(QObject):
    """State and actions of the Materials workspace.

    Also a ``GuiStateSection`` named ``"materials"`` holding the palette,
    compensation mode, strip visibility and last finder settings.

    Signals:
        rowsChanged: ``list[DesignGlassRow]`` after any document change.
        focusChanged: Focused surface index or None.
        paletteChanged: The new ``Palette``.
        candidateChanged: The candidate ``GlassRef`` or None.
        previewReady: A ``PreviewResult`` for the latest request.
        finderReady: ``list[FinderCandidate]``.
        busyChanged: Whether preview or finder work is pending.
    """

    rowsChanged = Signal(list)
    focusChanged = Signal(object)
    paletteChanged = Signal(object)
    candidateChanged = Signal(object)
    previewReady = Signal(object)
    finderReady = Signal(list)
    busyChanged = Signal(bool)

    name = "materials"
    schema = 1

    def __init__(self, connector: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._connector = connector

    # -- GuiStateSection ------------------------------------------------

    def capture(self) -> dict:
        """Return the section's JSON-serializable state."""
        raise NotImplementedError

    def restore(self, data: dict | None) -> None:
        """Restore a captured state; None resets to defaults."""
        raise NotImplementedError

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Follow inserted/deleted surfaces; return human-readable removals."""
        raise NotImplementedError

    # -- queries --------------------------------------------------------

    def rows(self) -> list[DesignGlassRow]:
        """Return the design glass rows of the active configuration."""
        raise NotImplementedError

    def focused_surface(self) -> int | None:
        """Return the focused surface index, or None."""
        raise NotImplementedError

    def candidate(self) -> GlassRef | None:
        """Return the candidate glass, or None."""
        raise NotImplementedError

    def palette(self) -> Palette:
        """Return the current palette."""
        raise NotImplementedError

    def compensation(self) -> Compensation:
        """Return the current compensation mode."""
        raise NotImplementedError

    # -- actions --------------------------------------------------------

    def focus_surface(self, surface: int | None) -> None:
        """Focus a surface (syncs the shared surface selection)."""
        raise NotImplementedError

    def set_candidate(self, ref: GlassRef | None) -> None:
        """Set the candidate glass and request a full preview if focused."""
        raise NotImplementedError

    def apply(
        self,
        swaps: list[tuple[int, GlassRef]],
        powers: list[tuple[int, float]] | None = None,
    ) -> None:
        """Apply substitutions as one undo entry.

        Args:
            swaps: ``(surface, glass)`` pairs.
            powers: Target element powers keyed by first surface (finder),
                or None to hold current powers per the compensation mode.
        """
        raise NotImplementedError

    def set_palette(self, palette: Palette) -> None:
        """Replace the palette as one GUI-state undo step."""
        raise NotImplementedError

    def set_compensation(self, mode: Compensation) -> None:
        """Choose power-preserving refocus or raw substitution."""
        raise NotImplementedError

    def request_preview(
        self,
        swaps: list[tuple[int, GlassRef]],
        *,
        fidelity: str = "coarse",
        powers: list[tuple[int, float]] | None = None,
    ) -> PreviewRequest | None:
        """Queue a latest-wins preview; result arrives on ``previewReady``.

        Returns:
            The request, or None when no preview is possible.
        """
        raise NotImplementedError

    def run_finder(self, request: FinderRequest) -> None:
        """Start the pair/triplet finder; results arrive on ``finderReady``."""
        raise NotImplementedError

    def set_vary(self, surface: int, mode: VaryMode) -> None:
        """Set a row's optimization mode (writes optimization variables)."""
        raise NotImplementedError

    def make_real(self, surface: int) -> list[GlassRef]:
        """Return the nearest palette glasses to a model glass row."""
        raise NotImplementedError

    def shutdown(self) -> None:
        """Cancel pending work."""
        raise NotImplementedError
