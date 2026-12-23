"""Pages of the analysis panel, without widgets.

A page holds the settings of one analysis, its last result and the state of its
job. The panel shows the current page.
"""

from __future__ import annotations

import copy
import uuid
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland_gui.services.calculation_jobs import DocumentState
    from optiland_gui.services.job_records import (
        BackendConfig,
        DocumentToken,
        JobRequest,
        JobResult,
    )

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
    """The open analysis pages and which one is current.

    Args:
        document_state: Gives the current revision of the open lens.
        clock: Returns the time in seconds, to measure how long a run takes.
    """

    def __init__(
        self, document_state: DocumentState, clock: Callable[[], float]
    ) -> None:
        self._document_state = document_state
        self._clock = clock
        self.items: list[AnalysisPage] = []
        #: Position of the current page, or -1 for none.
        self.current_index = -1
        #: The most memory that the results of all pages may use, in bytes.
        self.result_budget = 128 * 1024 * 1024
        #: Identifiers of pages with a run that the user did not ask for.
        self.auto_runs: set[str] = set()
        self._start_times: dict[str, float] = {}
        self._durations: dict[str, float] = {}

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

    def record_request(
        self, page: AnalysisPage, request: JobRequest, *, keep_draft: bool = False
    ) -> None:
        """Note that a run of *page* was submitted.

        Args:
            page: The page. It does not have to be among the open pages yet.
            request: The submitted job.
            keep_draft: Keep inputs that the user has not applied.
        """
        page.update(
            constructor_args_used=copy.deepcopy(request.parameters["constructor_args"]),
            view_args=copy.deepcopy(request.parameters["view_args"]),
            state="queued",
            error="",
            requested_token=request.document,
        )
        if not keep_draft:
            page.update(settings_dirty=False, draft_settings=None)
        self._start_times[page["page_id"]] = self._clock()

    def record_state(self, page_id: str, state: str) -> AnalysisPage | None:
        """Note a new job state.

        Args:
            page_id: Identifier of the page.
            state: The state that the runner reports.

        Returns:
            The page, or ``None`` if it was removed.
        """
        if state == "running" and page_id in self._start_times:
            # Measure from here: the time in the queue is not part of the run.
            self._start_times[page_id] = self._clock()
        page = self.find(page_id)
        if page is not None:
            page["state"] = state
        return page

    def record_result(self, page_id: str, result: JobResult) -> AnalysisPage | None:
        """Store what a finished job returned.

        A failed or cancelled run keeps the previous result.

        Args:
            page_id: Identifier of the page.
            result: The result of the job.

        Returns:
            The page, or ``None`` if it was removed.
        """
        was_auto = page_id in self.auto_runs
        self.auto_runs.discard(page_id)
        start_time = self._start_times.pop(page_id, None)
        page = self.find(page_id)
        if page is None:
            return None
        succeeded = result.status == "succeeded"
        is_auto = was_auto or result.request.cancel_on_document_change
        if succeeded and is_auto and self._is_superseded(result.request):
            page["state"] = "cancelled"
            return page
        page["state"] = result.status
        page["error"] = result.error if result.status == "failed" else ""
        if succeeded:
            if start_time is not None:
                self._durations[page["name"]] = max(0.0, self._clock() - start_time)
            self._store_result(page, result)
        return page

    def _is_superseded(self, request: JobRequest) -> bool:
        """Return whether the lens changed after *request* was made."""
        return request.document != self._document_state.token

    def _store_result(self, page: AnalysisPage, result: JobResult) -> None:
        """Keep a completed result, or fail the page if there is no room for it."""
        # Clones share their data, so count each result once.
        retained = {
            id(p.get("prepared")): p.get("size_bytes", 0)
            for p in self.items
            if p is not page
        }
        size = result.data["size_bytes"]
        if sum(retained.values()) + size > self.result_budget:
            page["state"] = "failed"
            page["error"] = (
                "Analysis result budget exceeded (128 MiB); "
                "close completed pages and retry."
            )
            return
        page.update(
            prepared=result.data["plot"],
            size_bytes=size,
            result_token=result.request.document,
            result_backend=result.request.snapshot.backend,
            result_summary=result.data["summary"],
            warnings=result.data.get("warnings", []),
            result_settings=copy.deepcopy(result.request.parameters),
            figsize=result.data["plot"]["figsize"],
        )

    def last_duration(self, name: str) -> float | None:
        """Return how long the last run of an analysis took, in seconds.

        Args:
            name: Display name of the analysis.

        Returns:
            The duration, or ``None`` if no run has completed.
        """
        return self._durations.get(name)
