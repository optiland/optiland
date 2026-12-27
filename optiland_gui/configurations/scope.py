"""Lets an optimization run cover all configurations of the lens."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland_gui.services._configuration_problem import RunScope, plan_variables
from optiland_gui.services._optimization_scope import ProblemScope

from . import goals
from .model import ConfigurationSet
from .variables import row_variables, switch_variables

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland_gui.services.document import Document
    from optiland_gui.services.optimization_service import OptimizationService

    from .service import ConfigurationService


class ConfigurationScope(ProblemScope):
    """The scope of a run over the configurations of the open lens.

    With one configuration it does the same as its base class.

    Args:
        service: Owns the table.
        document: The open document.
        optimization: Owns the variables and the goals.

    Attributes:
        options: Which configurations and values the next run covers.
    """

    def __init__(
        self,
        service: ConfigurationService,
        document: Document,
        optimization: OptimizationService,
    ) -> None:
        super().__init__(document)
        self._service = service
        self._optimization = optimization
        self._started = service.configurations
        self.options = RunScope()

    def parameters(self) -> dict:
        """Return the table and the options, nothing for a plain lens."""
        self._started = self._service.configurations
        if self._started.is_single:
            return {}
        return {
            "configurations": {
                "set": self._started.to_dict(),
                "active_only": self.options.active_only,
                "own_only": self.options.own_only,
            }
        }

    def planned_variables(self, variables: list[dict]) -> list[dict]:
        """Return the shared variables and the free cells of the run."""
        table = self._service.configurations
        if table.is_single:
            return variables
        return plan_variables(self._document.optic, table, variables, self.options)

    def positions(self, variables: list[dict]) -> list[int | None] | None:
        """Tell where the run's vector holds the variables of the open lens."""
        table = self._service.configurations
        if table.is_single:
            return None
        here = (None, table.active_id)
        planned = [
            {name: value for name, value in entry.items() if name != "configuration"}
            if entry["configuration"] in here
            else None
            for entry in self.planned_variables(variables)
        ]
        return [planned.index(v) if v in planned else None for v in variables]

    def obstacle(self) -> str:
        """Say why a run over the configurations cannot start, or ``""``."""
        table = self._service.configurations
        if table.is_single:
            return ""
        variables = self._optimization.get_variables()
        if any(v["type"] == "material" for v in variables):
            return "Glass variables cannot be optimized over configurations."
        if not self.options.active_only and not any(
            c.enabled for c in table.configurations
        ):
            return "No configuration is included in the optimization."
        if not self.planned_variables(variables):
            return "No value is free in the configurations to optimize."
        return ""

    def adopt(self, candidate: Optic, previous: dict, data: dict) -> None:
        """Replace lens and table by a result, as one undo step.

        The configuration that was active when the run started becomes the
        active one again, because the lens of the result is its lens.

        Args:
            candidate: The optimized lens.
            previous: Not used with several configurations: the undo step also
                needs the table as it is now.
            data: The result of the job.
        """
        present = self._service.configurations
        if present.is_single and "configurations" not in data:
            super().adopt(candidate, previous, data)
            return
        before = self._service.state()
        table = self._solved_table(present, data)
        variables = None
        if table.active_id in _ids(present) - {present.active_id}:
            variables = switch_variables(
                self._optimization.get_variables(),
                row_variables(self._document.optic, present.keys),
                present.column(table.active_id),
            )
        operands = _goals_for(table, self._optimization.get_operands())
        self._document.optic = candidate
        self._service.commit(before, table, variables, operands, "replacement")

    def _solved_table(self, present: ConfigurationSet, data: dict) -> ConfigurationSet:
        """Return the table that belongs to the lens of a result."""
        if "configurations" in data:
            solved = ConfigurationSet.from_dict(data["configurations"])
            # A new name or weight does not make the result another one.
            for member in _ids(solved) & _ids(present):
                now = present.configuration(member)
                solved = solved.update(
                    member, name=now.name, weight=now.weight, enabled=now.enabled
                )
            return solved
        # The run knew one configuration; others were added since.
        active = self._started.active_id
        if active == present.active_id:
            return present
        if active in _ids(present):
            leaving = self._service.complete_column(present.active_id)
            return present.activate(active, leaving)
        return self._started


def _ids(table: ConfigurationSet) -> set[str]:
    return {c.id for c in table.configurations}


def _goals_for(table: ConfigurationSet, operands: list[dict]) -> list[dict]:
    """Drop the overrides of configurations that the table does not have."""
    if table.is_single:
        return goals.collapse(operands, table.active_id)
    known = {member for goal in operands for member in goal.get(goals.KEY, {})}
    for member in known - _ids(table):
        operands = goals.remove_configuration(operands, member)
    return operands
