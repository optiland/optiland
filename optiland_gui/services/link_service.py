"""Create, edit and remove the links of the open lens.

The rules of links live in :mod:`~optiland_gui.services.surface_links`. This
service applies them to the document: every change is tried on a detached copy
first and is one undo step, and a cell never is both linked and a free
optimization variable.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from optiland.optic import Optic

from .link_remap import capture_links, renumber_links
from .link_solver import drop_link, put_link, try_link
from .surface_links import (
    PARAMETERS,
    FollowSpec,
    Link,
    LinkConflictError,
    LinkError,
    SolveSpec,
    controlling_link,
    find_links,
    read_value,
    unlinkable_reason,
)
from .surface_parameters import free_state, get_descriptor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from .document import Document
    from .optimization_service import OptimizationService


@dataclass(frozen=True)
class LinkPreview:
    """What a link would do to its cell.

    Attributes:
        before: The present value.
        after: The value with the link.
        warning: Something to think about, or an empty string.
    """

    before: float
    after: float
    warning: str = ""


class LinkService:
    """Edits the pickups and solves of the open lens.

    Args:
        document: The open document.
        optimization: Owns the free variables.
        notify: Shows a toast: ``notify(message, severity, sub_message=...)``.
    """

    def __init__(
        self,
        document: Document,
        optimization: OptimizationService,
        notify: Callable[..., None],
    ) -> None:
        self._document = document
        self._optimization = optimization
        self._notify = notify

    # ------------------------------------------------------------------
    # Questions
    # ------------------------------------------------------------------

    @property
    def optic(self) -> Optic:
        """The open lens."""
        return self._document.optic

    def link(self, row: int, parameter: str) -> Link | None:
        """Return the link of a cell of the open lens, if it has one."""
        return controlling_link(self._document.optic, row, parameter)

    def variable_index(self, row: int, parameter: str) -> int | None:
        """Return the position of a cell in the variable list, or None if fixed."""
        descriptor = get_descriptor(self._document.optic, row, parameter)
        if descriptor is None:
            return None
        state = free_state(self._optimization.get_variables(), descriptor)
        return None if state is None else state.index

    def can_free(self, row: int, parameter: str) -> bool:
        """Whether the optimizer can vary a cell."""
        descriptor = get_descriptor(self._document.optic, row, parameter)
        return descriptor is not None and descriptor.can_free

    def preview(self, spec: FollowSpec | SolveSpec) -> LinkPreview:
        """Calculate a link on a detached copy; the open lens is not changed.

        Args:
            spec: The wanted link.

        Raises:
            LinkError: If the link makes no sense or does not work.
        """
        before = read_value(self._document.optic, spec.row, spec.parameter)
        after = try_link(Optic.from_dict(self._document.capture()), spec)
        warning = ""
        if spec.parameter == "thickness" and after < 0 <= before:
            warning = "The thickness becomes negative."
        return LinkPreview(before, after, warning)

    # ------------------------------------------------------------------
    # Edits
    # ------------------------------------------------------------------

    def apply(self, spec: FollowSpec | SolveSpec, *, replace: bool = False) -> None:
        """Link a cell as one undo step.

        Args:
            spec: The wanted link.
            replace: Whether to replace the present link of the cell, or its free
                variable.

        Raises:
            LinkConflictError: If the cell has an owner and ``replace`` is False.
            LinkError: If the link makes no sense or does not work. The lens is
                unchanged.
        """
        row, parameter = spec.row, spec.parameter
        variable = self.variable_index(row, parameter)
        if not replace and self.link(row, parameter) is not None:
            raise LinkConflictError(f"Surface {row} {parameter} already has a link.")
        if not replace and variable is not None:
            raise LinkConflictError(
                f"Surface {row} {parameter} is free for optimization."
            )
        self.preview(spec)
        before = self._document.capture()
        try:
            put_link(self._document.optic, spec)
        except LinkError:
            self._document.restore(before)
            raise
        self._document.commit(before, surface_indices=(row,))
        if variable is not None:
            # Part of the history step above, which already holds the variable.
            self._optimization.remove_variables([variable])

    def remove(self, row: int, parameter: str) -> None:
        """Remove the link of a cell as one undo step; the value stays."""
        if self.link(row, parameter) is None:
            return
        before = self._document.capture()
        drop_link(self._document.optic, row, parameter)
        self._document.commit(before, surface_indices=(row,))

    def replace_with_variable(self, row: int, parameter: str) -> None:
        """Turn a linked cell into a free variable as one undo step."""
        descriptor = get_descriptor(self._document.optic, row, parameter)
        if descriptor is None or not descriptor.can_free:
            raise LinkError(f"The optimizer cannot vary surface {row} {parameter}.")
        self.remove(row, parameter)
        if self.variable_index(row, parameter) is None:
            # Part of the history step of the removal.
            self._optimization.add_variables([descriptor.variable_definition()])

    # ------------------------------------------------------------------
    # Guards for other edits
    # ------------------------------------------------------------------

    def refuse_edit(self, row: int, parameter: str | None) -> bool:
        """Refuse a typed value for a linked cell, and say why.

        Args:
            row: Surface index.
            parameter: The edited parameter, or None if it cannot be linked.

        Returns:
            True if the cell is linked.
        """
        link = self.link(row, parameter) if parameter in PARAMETERS else None
        if link is None:
            return False
        self._notify(
            f"Surface {row} {parameter} is linked",
            "info",
            sub_message=f"{link.description}. Remove the link to type a value.",
        )
        return True

    def refuse_variable(self, definition: Mapping[str, object]) -> bool:
        """Refuse a variable for a linked cell, and say how to replace the link.

        Args:
            definition: The variable, with ``type`` and ``surface_number``.

        Returns:
            True if the cell is linked.
        """
        parameter, row = definition.get("type"), definition.get("surface_number")
        if parameter not in PARAMETERS or not isinstance(row, int):
            return False
        link = self.link(row, parameter)
        if link is None:
            return False
        self._notify(
            f"Surface {row} {parameter} is linked, so it cannot be a variable",
            "warning",
            sub_message=f"{link.description}. Right-click the cell in the Lens Editor "
            "to free it instead.",
        )
        return True

    # ------------------------------------------------------------------
    # Structural edits
    # ------------------------------------------------------------------

    @contextmanager
    def following(self, mapping: Mapping[int, int | None]) -> Iterator[list]:
        """Make links follow the surfaces that the block adds, removes or moves.

        Args:
            mapping: Old surface number to new number, or None if deleted.

        Yields:
            A list that afterwards holds the cells whose link was dropped, for
            :meth:`report_dropped`.
        """
        optic = self._document.optic
        captured = capture_links(optic)
        free = self._free_cells() if captured.solves else set()
        dropped: list[tuple[int, str]] = []
        yield dropped
        dropped += [
            (mapping.get(row, row), parameter)
            for row, parameter in renumber_links(optic, captured, mapping, free)
        ]

    def _free_cells(self) -> set[tuple[int, str]]:
        return {
            (definition.get("surface_number"), definition.get("type"))
            for definition in self._optimization.get_variables()
            if definition.get("type") in PARAMETERS
        }

    def drop_unusable(self, row: int) -> list[tuple[int, str]]:
        """Remove links that a new surface type no longer supports.

        Args:
            row: The surface whose type changed.

        Returns:
            The cells whose link was dropped, for :meth:`report_dropped`.
        """
        optic = self._document.optic
        dropped = []
        for (target, parameter), link in find_links(optic).items():
            if parameter not in PARAMETERS:
                continue
            ends = {target, link.source_row} if link.follows else {target}
            if row in ends and unlinkable_reason(optic, row, parameter):
                drop_link(optic, target, parameter)
                dropped.append((target, parameter))
        return dropped

    def report_dropped(self, cells: list[tuple[int | None, str]]) -> None:
        """Tell the user which links an edit removed.

        Args:
            cells: New surface number, or None if the surface is gone, and
                parameter.
        """
        if not cells:
            return
        names = [
            f"{parameter} of the deleted surface"
            if row is None
            else f"surface {row} {parameter}"
            for row, parameter in cells
        ]
        title = "Link removed" if len(cells) == 1 else "Links removed"
        self._notify(
            f"{title}: {', '.join(names)}",
            "info",
            sub_message="The values stay as they were. Ctrl+Z to undo",
        )
