"""Live Tune in the 2D view: the moving lens over the one it started from."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from optiland_gui.services.tune_service import TuneService


class TunePreviewMixin:
    """Shows tuning previews in :class:`~.viewer_panel.MatplotlibViewer`.

    It shares the preview state of the viewer, as only one preview can be on the
    canvas. ``_tuning`` is ``"live"`` while a slider moves and ``"released"``
    until the layout of the changed lens replaces the preview.
    """

    def follow_tuning(self, service: TuneService) -> None:
        """Show the previews of a tuning session.

        Args:
            service: The session.
        """
        # The preview must show the very ray set the layout shows.
        service.frames.layout_options = self._layout_parameters
        service.previewMoved.connect(self.show_tuning)
        service.previewCommitted.connect(self.release_tuning)
        service.previewDropped.connect(self.drop_tuning)

    def show_tuning(self, scene: dict[str, Any], ghost: dict[str, Any]) -> None:
        """Draw a lens that is being tuned.

        Args:
            scene: Prepared layout of the lens.
            ghost: Prepared layout of the lens that tuning started from.
        """
        self.end_inspection()
        if self._tuning != "live":
            self.drop_tuning()
            self._start_preview(ghost, "Live Tune \u00b7 release to apply")
            self._tuning = "live"
        self._preview_scene = scene
        self._draw_preview(scene)

    def release_tuning(self) -> None:
        """Keep the tuned lens in view until its own layout is ready."""
        if self._tuning:
            self._tuning = "released"
            self.preview_badge.hide()

    def drop_tuning(self) -> None:
        """Show the open lens again."""
        if self._tuning:
            self.end_preview()

    def _start_preview(self, ghost: dict[str, Any], text: str) -> None:
        """Take the canvas for a preview over a ghost, with a badge."""
        self._preview_active = True
        self._preview_ghost = ghost
        self._preview_bounds = None
        self._preview_edit_token = self.connector.document_state.edit_token
        self._preview_context = {
            "document_id": self.connector.document_state.token.document_id,
            "surface_identities": tuple(self.connector.get_optic().surfaces),
        }
        self._set_badge(text, "live")
