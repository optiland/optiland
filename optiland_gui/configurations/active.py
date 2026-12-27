"""The optimization setup as the active configuration sees it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import goals
from .variables import row_of, row_variables

if TYPE_CHECKING:
    from optiland_gui.services.document import Document
    from optiland_gui.services.optimization_service import OptimizationService

    from .service import ConfigurationService


class ActiveView:
    """Answers what the goals and variables of the setup mean for the open lens.

    With one configuration it hands on the setup unchanged.

    Args:
        service: Owns the configurations.
        document: Owns the lens.
        optimization: Owns the goals and the variables.
    """

    def __init__(
        self,
        service: ConfigurationService,
        document: Document,
        optimization: OptimizationService,
    ) -> None:
        self._service = service
        self._document = document
        self._optimization = optimization

    @property
    def name(self) -> str:
        """Name of the active configuration, ``""`` if there is only one."""
        table = self._service.configurations
        return "" if table.is_single else table.active.name

    def goals(self) -> list[dict]:
        """Return the goals with the values of the active configuration.

        The positions are those of the optimization setup, so a goal that is off
        stays in the list, with weight 0.
        """
        operands = self._optimization.get_operands()
        if not self.name:
            return operands
        member = self._service.configurations.active_id
        shown = []
        for operand in operands:
            goal = goals.goal_in(operand, member)
            if goal is None:
                goal = {**goals.clear_overrides(operand), "weight": 0.0}
            shown.append(goal)
        return shown

    def goal_note(self, index: int) -> str:
        """Say how a goal differs between configurations, or return ``""``.

        Args:
            index: Position in the operands of the optimization setup.
        """
        if not self.name:
            return ""
        operand = self._optimization.get_operands()[index]
        overrides = {k: v for k, v in operand.get(goals.KEY, {}).items() if v}
        member = self._service.configurations.active_id
        if member not in overrides:
            return "Other configurations differ." if overrides else ""
        if goals.goal_in(operand, member) is None:
            return f"Off in {self.name}."
        return f"Set for {self.name} only."

    def set_goal(self, index: int, name: str, value: Any) -> bool:
        """Change a goal where the active configuration has its value from.

        Args:
            index: Position in the operands of the optimization setup.
            name: ``"target"`` or ``"weight"``.
            value: The new value.

        Returns:
            False if the value is the shared one, which this does not change.
        """
        if not self.name:
            return False
        member = self._service.configurations.active_id
        operand = self._optimization.get_operands()[index]
        own = operand.get(goals.KEY, {}).get(member, {})
        sources = goals.LIMITS + ("target",) if name == "target" else (name,)
        if own.get("enabled", True) and not any(s in own for s in sources):
            return False
        self._service.cells.set_goal(index, member, enabled=True, **{name: value})
        return True

    def variable_notes(self, variables: list[dict]) -> list[str]:
        """Return whose value each variable is, ``""`` with one configuration.

        Args:
            variables: Variable definitions of the optimization setup.
        """
        if not self.name:
            return [""] * len(variables)
        keys = self._service.configurations.keys
        rows = row_variables(self._document.optic, keys)
        return [self.name if row_of(v, rows) else "shared" for v in variables]


def active_goals(connector: Any) -> list[dict]:
    """Return the goals of a connector as its active configuration sees them.

    Args:
        connector: The connector of the application, or a part of it that has
            no configurations.
    """
    service = getattr(connector, "configurations", None)
    if service is None:
        return connector.get_optimization_operands()
    return service.active_view.goals()


def goal_note(connector: Any, index: int) -> str:
    """Return :meth:`ActiveView.goal_note`, ``""`` without configurations.

    Args:
        connector: See :func:`active_goals`.
        index: Position in the operands of the optimization setup.
    """
    service = getattr(connector, "configurations", None)
    return "" if service is None else service.active_view.goal_note(index)
