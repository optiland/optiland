"""Edits the rows, the values and the goals of the configuration table."""

from __future__ import annotations

import copy
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from . import goals
from .model import Cell, Freedom, ParameterRow
from .parameters import apply_column, usable_parameter
from .variables import freedom_of, row_variables, with_freedom

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from optiland.optic import Optic
    from optiland_gui.services.document import Document
    from optiland_gui.services.optimization_service import OptimizationService

    from .model import ParameterKey
    from .service import ConfigurationService

logger = logging.getLogger(__name__)


class CellEdits:
    """Edits what the configurations differ in; each edit is one undo step.

    An edit that cannot be made changes nothing, tells the user why and returns
    False.

    Args:
        service: Owns the table and records the edits.
        document: The open document.
        optimization: Owns the goals, and the free values of the active
            configuration.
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

    # ------------------------------------------------------------------
    # Rows and cells
    # ------------------------------------------------------------------

    def add_row(self, key: ParameterKey) -> bool:
        """Let a parameter differ; it starts with its present value everywhere."""
        now = self._service.configurations
        parameter, reason = usable_parameter(self._document.optic, key)
        if now.is_single:
            reason = "Add a second configuration first."
        if key in now.keys:
            reason = "It already differs per configuration."
        if parameter is None or reason:
            return self._service.refuse("The value stays shared", reason)
        row = ParameterRow(key, parameter.label)
        # The column of a table with this row reads its value and free state.
        cell = Cell(parameter.read(self._document.optic), self._active_freedom(key))
        self._service.edit("Vary per configuration", now.add_row(row, cell))
        return True

    def remove_row(self, key: ParameterKey) -> None:
        """Share a parameter again; every configuration takes the active value."""
        table = self._service.configurations.remove_row(key)
        self._service.edit("Same in all configurations", table)

    def set_values(
        self,
        values: Mapping[tuple[ParameterKey, str], float],
        targets: Mapping[tuple[int, str], float] | None = None,
    ) -> bool:
        """Type values into the table, as one undo step.

        Args:
            values: New values by row and configuration id.
            targets: New goal targets by goal index and configuration id.

        Returns:
            Whether all of them were accepted. If one is refused, none is set.
        """
        now = self._service.configurations
        table = now
        active = {}
        trial = copy.deepcopy(self._document.optic) if values else None
        for (key, configuration_id), value in values.items():
            reason = _refusal(trial, key, value)
            if reason:
                return self._service.refuse("The value was not changed", reason)
            if configuration_id == now.active_id:
                active[key] = Cell(value)
            else:
                old = table.column(configuration_id)[key]
                new = replace(old, value=value)
                table = table.set_cell(key, configuration_id, new)
        operands = self._optimization.get_operands()
        for (index, configuration_id), target in (targets or {}).items():
            operands[index] = goals.set_override(
                operands[index], configuration_id, target=target
            )
        if not active:
            self._service.edit("Edit configurations", table, operands=operands)
            return True
        before = self._service.state()
        apply_column(self._document.optic, active)
        try:
            self._service.commit(before, table, operands=operands)
        except ValueError:
            # The document took the edit back and said why.
            return False
        return True

    def copy_value(self, key: ParameterKey, configuration_id: str) -> bool:
        """Give every configuration the value that one of them has."""
        value = self._service.column(configuration_id)[key].value
        others = self._service.configurations.configurations
        return self.set_values({(key, c.id): value for c in others})

    def set_freedom(
        self,
        key: ParameterKey,
        freedom: Freedom | None,
        configuration_ids: Iterable[str],
    ) -> bool:
        """Free cells for the optimizer, change their bounds, or fix them.

        Args:
            key: The row.
            freedom: The bounds, None to fix the cells.
            configuration_ids: The configurations whose cell changes.
        """
        table = self._service.configurations
        parameter, reason = usable_parameter(self._document.optic, key)
        definition = None if parameter is None else parameter.variable()
        if definition is None:
            reason = reason or "The optimizer cannot change this value."
            return self._service.refuse("The value stays fixed", reason)
        variables = self._optimization.get_variables()
        for configuration_id in configuration_ids:
            if configuration_id == table.active_id:
                variables = with_freedom(variables, definition, freedom)
            else:
                old = table.column(configuration_id)[key]
                cell = replace(old, freedom=freedom)
                table = table.set_cell(key, configuration_id, cell)
        self._service.edit("Edit free values", table, variables=variables)
        return True

    def set_free_everywhere(self, key: ParameterKey, free: bool) -> bool:
        """Free or fix a row in all configurations; free cells keep their bounds."""
        ids = [c.id for c in self._service.configurations.configurations]
        cells = {i: self._service.column(i).get(key) for i in ids}
        changed = [i for i, c in cells.items() if c and bool(c.freedom) != free]
        return self.set_freedom(key, Freedom() if free else None, changed)

    def _active_freedom(self, key: ParameterKey) -> Freedom | None:
        rows = row_variables(self._document.optic, (key,))
        variables = self._optimization.get_variables()
        return freedom_of(variables, rows[key]) if key in rows else None

    # ------------------------------------------------------------------
    # Goals
    # ------------------------------------------------------------------

    def set_goal(self, index: int, configuration_id: str, **values: Any) -> None:
        """Change a goal in one configuration.

        Args:
            index: Position in the operands of the optimization setup.
            configuration_id: The configuration.
            **values: See :data:`~.goals.FIELDS`.
        """
        operands = self._optimization.get_operands()
        operands[index] = goals.set_override(
            operands[index], configuration_id, **values
        )
        self._edit_goals("Edit operand target", operands)

    def share_goal(self, index: int, configuration_id: str) -> None:
        """Make a goal the same everywhere, as one configuration has it."""
        operands = self._optimization.get_operands()
        shared = goals.collapse([operands[index]], configuration_id)
        operands[index] = (shared or [goals.clear_overrides(operands[index])])[0]
        self._edit_goals("Same target in all configurations", operands)

    def _edit_goals(self, label: str, operands: list[dict]) -> None:
        table = self._service.configurations
        self._service.edit(label, table, operands=operands)


def _refusal(trial: Optic, key: ParameterKey, value: float) -> str:
    """Say why a lens cannot have a value, or return ``""``.

    A value of an inactive configuration has to be refused when it is typed, not
    when that configuration is opened.

    Args:
        trial: A copy of the lens, which is changed.
        key: The parameter.
        value: Its new value.
    """
    try:
        skipped = apply_column(trial, {key: Cell(value)})
    except Exception as error:
        logger.debug("The lens refuses a value.", exc_info=True)
        return str(error)
    return skipped.get(key, "")
