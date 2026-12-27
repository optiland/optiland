"""What one optimization run covers, and how its result reaches the document."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.optic import Optic

    from .document import Document


class ProblemScope:
    """The scope of a run over the open lens alone.

    A lens with several configurations replaces it by a subclass, so the
    optimization service need not know about configurations.

    Args:
        document: The open document.
    """

    def __init__(self, document: Document) -> None:
        self._document = document

    def parameters(self) -> dict:
        """Return additional parameters of the job that starts now."""
        return {}

    def planned_variables(self, variables: list[dict]) -> list[dict]:
        """Return the definitions that the run will change, in its own order.

        Args:
            variables: The variables of the optimization setup.
        """
        return variables

    def positions(self, variables: list[dict]) -> list[int | None] | None:
        """Tell where the run's vector holds the variables of the open lens.

        Args:
            variables: The variables of the optimization setup.

        Returns:
            For each variable its index in the vector, or None if the run
            leaves it alone. None if both have the same order.
        """
        return None

    def adopt(self, candidate: Optic, previous: dict, data: dict) -> None:
        """Make a result the content of the document, as one undo step.

        Args:
            candidate: The optimized lens.
            previous: The document before the run, for the undo step.
            data: The result of the job.
        """
        self._document.optic = candidate
        self._document.commit(previous, "replacement")


def bounds_problem(solver: str, bounds_mode: str, variables: list[dict]) -> str | None:
    """Check that the bounds of the variables suit an optimizer.

    Args:
        solver: The name of the optimizer.
        bounds_mode: ``"required"``, ``"rejected"`` or ``"none"``.
        variables: The variables of the run.

    Returns:
        What is wrong, or None.
    """
    limits = [(v.get("min_val"), v.get("max_val")) for v in variables]
    if bounds_mode == "required" and any(None in pair for pair in limits):
        return (
            f"{solver} requires bounds on all variables. Set Min/Max for each variable."
        )
    if bounds_mode == "rejected" and any(pair != (None, None) for pair in limits):
        return f"{solver} does not accept bounds. Remove Min/Max from all variables."
    return None


def run_details(data: dict) -> dict:
    """Return what the result bar and the monitor show beside the merit.

    Args:
        data: The result of the job.

    Returns:
        ``configuration_merits`` by configuration id, nothing for a plain lens.
    """
    merits = data.get("configuration_merits")
    return {} if merits is None else {"configuration_merits": merits["final"]}
