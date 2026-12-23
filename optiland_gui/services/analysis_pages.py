"""Pages of the analysis panel, without widgets.

A page holds the settings of one analysis, its last result and the state of its
job. The panel shows the current page.
"""

from __future__ import annotations

import copy
import uuid
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    from optiland_gui.services.job_records import BackendConfig, DocumentToken

#: The most pages that can be open.
PAGE_LIMIT = 16


class AnalysisPage(TypedDict, total=False):
    """One page. A key is absent until the page has a value for it."""

    page_id: str
    name: str
    #: "idle", then the states of the job: "queued", "running" and so on.
    state: str
    stage: str
    error: str
    # Settings of the last request, and inputs that were not applied yet.
    constructor_args_used: dict[str, Any]
    view_args: dict[str, Any]
    settings_dirty: bool
    draft_settings: dict[str, Any] | None
    requested_token: DocumentToken
    # The last completed result. A rerun or a failure keeps it.
    prepared: dict[str, Any] | None
    size_bytes: int
    result_token: DocumentToken
    result_backend: BackendConfig
    result_summary: str
    result_settings: dict[str, Any]
    warnings: list[str]
    figsize: tuple[float, float]


class AnalysisPages:
    """The open analysis pages and which one is current."""

    def __init__(self) -> None:
        self.items: list[AnalysisPage] = []
        #: Position of the current page, or -1 for none.
        self.current_index = -1

    @property
    def current(self) -> AnalysisPage | None:
        """The current page, or ``None``."""
        if 0 <= self.current_index < len(self.items):
            return self.items[self.current_index]
        return None

    @property
    def is_full(self) -> bool:
        """Whether no further page can be opened."""
        return len(self.items) >= PAGE_LIMIT

    def find(self, page_id: str) -> AnalysisPage | None:
        """Return the page with this identifier, or ``None`` if it was removed."""
        return next((p for p in self.items if p["page_id"] == page_id), None)

    @staticmethod
    def new_page(name: str) -> AnalysisPage:
        """Return an empty page for an analysis, not yet among the open pages."""
        return {
            "page_id": uuid.uuid4().hex,
            "name": name,
            "prepared": None,
            "state": "idle",
            "error": "",
            "constructor_args_used": {},
            "view_args": {},
        }

    def clone(self, index: int) -> None:
        """Append a copy of a page that shares its result but not its settings.

        Args:
            index: Position of the page to copy.
        """
        original = self.items[index]
        self.items.append(
            {
                **original,
                "page_id": uuid.uuid4().hex,
                "constructor_args_used": copy.deepcopy(
                    original["constructor_args_used"]
                ),
                "view_args": copy.deepcopy(original["view_args"]),
                "draft_settings": copy.deepcopy(original.get("draft_settings")),
                "state": "succeeded" if original.get("prepared") else "idle",
                "error": "",
            }
        )

    def remove(self, index: int) -> AnalysisPage:
        """Remove a page. The current page stays current, or its neighbor does.

        Args:
            index: Position of the page to remove.

        Returns:
            The removed page, so that the caller can cancel its job.
        """
        removed = self.items.pop(index)
        if self.current_index > index:
            self.current_index -= 1
        # -1 when the last page is gone.
        self.current_index = min(self.current_index, len(self.items) - 1)
        return removed
