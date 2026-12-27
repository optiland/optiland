"""Edits the configurations of the open lens and switches between them.

The lens of the document is always the lens of the active configuration, so the
panels that show it need not know about configurations. The service is the only
code that writes a column of the table to that lens.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Signal

from optiland_gui.services.link_solver import settle

from . import goals
from .active import ActiveView
from .edits import CellEdits
from .model import Cell, Configuration
from .parameters import apply_column, read_column
from .scope import ConfigurationScope
from .section import ConfigurationSection
from .variables import freedom_of, row_variables, switch_variables

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from optiland_gui.services.document import Document
    from optiland_gui.services.history_service import HistoryService
    from optiland_gui.services.optimization_service import OptimizationService

    from .model import ConfigurationSet, ParameterKey

logger = logging.getLogger(__name__)

#: Above this number, the user is told once that runs get slower.
MANY_CONFIGURATIONS = 12


class ConfigurationService(QObject):
    """Owns the table of configurations of the open lens.

    Every edit is one undo step. Switching is not an edit: it changes what the
    document shows, so it leaves no undo step and no unsaved mark.

    An edit that cannot be made changes nothing, tells the user why and returns
    False.

    Args:
        document: The open document.
        optimization: Owns the goals, and the free values of the active
            configuration.
        history: Undo and redo steps that are still being prepared.
        notify: Shows a toast: ``notify(message, severity, sub_message=...)``.

    Attributes:
        cells: Edits the rows, the values and the goals of the table.
        scope: What the next optimization run covers.
        active_view: Goals and variables as the active configuration sees them.
        last_switch: The edit tokens of the document before and after the last
            switch. No result of any configuration changes between these two.
    """

    #: The table changed. The values of the active configuration are in the lens
    #: and its free values in the optimization setup, which have signals of
    #: their own. During an undo step the lens changes before the table, so
    #: listeners must not read both in a slot of ``opticChanged``.
    changed = Signal()
    #: :attr:`blocker` may have changed.
    blockerChanged = Signal()

    def __init__(
        self,
        document: Document,
        optimization: OptimizationService,
        history: HistoryService,
        notify: Callable[..., None],
    ) -> None:
        super().__init__(document)
        self._document = document
        self._optimization = optimization
        self._history = history
        self._notify = notify
        self._warned_many = False
        self.last_switch: tuple[object, object] | None = None
        self._section = ConfigurationSection(self.changed.emit)
        self.cells = CellEdits(self, document, optimization)
        self.scope = ConfigurationScope(self, document, optimization)
        self.active_view = ActiveView(self, document, optimization)
        optimization.scope = self.scope
        document.gui_state.register(self._section)
        for signal in (
            optimization.stateChanged,
            optimization.completed,
            optimization.failed,
            history.state_changed,
        ):
            signal.connect(lambda *_: self.blockerChanged.emit())

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    @property
    def configurations(self) -> ConfigurationSet:
        """The table. It has no cells for the active configuration."""
        return self._section.configurations

    @property
    def blocker(self) -> str:
        """Why the active configuration cannot change now, or ``""``."""
        if self._optimization.is_running:
            return "Wait until the optimization has finished."
        if self._history.busy:
            return "Wait until the undo or redo step has finished."
        return ""

    def column(self, configuration_id: str) -> dict[ParameterKey, Cell]:
        """Return the cells of any configuration.

        Rows that the lens cannot use now, for example because a pickup sets the
        value, are missing from the column of the active configuration.
        """
        now = self.configurations
        if configuration_id != now.active_id:
            return now.column(configuration_id)
        optic, variables = self._document.optic, self._optimization.get_variables()
        rows = row_variables(optic, now.keys)
        return {
            key: Cell(value, freedom_of(variables, rows[key]) if key in rows else None)
            for key, value in read_column(optic, now.keys).items()
        }

    def complete_column(self, configuration_id: str) -> dict[ParameterKey, Cell]:
        """Return :meth:`column` with a cell for every row.

        The lens has no value for a row that it cannot use now, so the
        neighbour's stands in. It is not applied before the row is usable again.
        """
        now = self.configurations
        spare = {} if now.is_single else now.column(_other(now))
        return {**spare, **self.column(configuration_id)}

    # ------------------------------------------------------------------
    # Switching
    # ------------------------------------------------------------------

    def activate(self, configuration_id: str) -> bool:
        """Open another configuration in the document.

        Args:
            configuration_id: The configuration.

        Returns:
            Whether it is the active one now. If the lens refuses one of its
            values, the present configuration stays open.
        """
        if configuration_id == self.configurations.active_id:
            return True
        if self.blocker:
            return self.refuse("Cannot switch now", self.blocker)
        switched = self._switch(configuration_id)
        if switched is None:
            return False
        table, variables = switched
        state = self._document.state
        before = state.edit_token
        with self._document.transaction():
            self._install(table, variables=variables)
            self._document.notify_change("optical")
            self.last_switch = (before, state.edit_token)
        self.changed.emit()
        return True

    def activate_neighbour(self, step: int) -> bool:
        """Switch to the next or previous configuration, around the ends.

        Args:
            step: 1 for the next, -1 for the previous.
        """
        columns = self.configurations.configurations
        index = columns.index(self.configurations.active)
        return self.activate(columns[(index + step) % len(columns)].id)

    def _switch(
        self, configuration_id: str
    ) -> tuple[ConfigurationSet, list[dict]] | None:
        """Write a column to the lens.

        Returns:
            The table and the variables that belong to the lens now. None if the
            column cannot be written; the lens is then as it was, and the user
            knows why.
        """
        now, optic = self.configurations, self._document.optic
        entering = now.column(configuration_id)
        leaving = self.complete_column(now.active_id)
        rows = row_variables(optic, now.keys)
        before = self._document.capture()
        try:
            skipped = apply_column(optic, entering)
            settle(optic)
        except Exception as error:
            logger.debug("A configuration cannot be opened.", exc_info=True)
            self._document.restore(before)
            name = now.configuration(configuration_id).name
            self.refuse(f"{name} cannot be opened", str(error))
            return None
        if skipped:
            self._report_skipped(skipped)
        variables = switch_variables(self._optimization.get_variables(), rows, entering)
        return now.activate(configuration_id, leaving), variables

    def _report_skipped(self, skipped: Mapping[ParameterKey, str]) -> None:
        names = [r.place for r in self.configurations.rows if r.key in skipped]
        self._notify(
            f"Not applied: {', '.join(names)}",
            "warning",
            sub_message=next(iter(skipped.values())),
        )

    # ------------------------------------------------------------------
    # Configurations
    # ------------------------------------------------------------------

    def add(self, source_id: str | None = None) -> str:
        """Add a copy of a configuration; the active one stays active.

        Args:
            source_id: The configuration to copy, whose copy follows it. None
                copies the active one to the end.

        Returns:
            The id of the new configuration.
        """
        now = self.configurations
        source = now.active if source_id is None else now.configuration(source_id)
        used = {c.name for c in now.configurations}
        if source_id is None:
            count = len(used) + 1
            name = _unused(lambda n: f"Configuration {count + n}", used)
            index = None
        else:
            name = _unused(
                lambda n: f"{source.name} copy{f' {n + 1}' if n else ''}", used
            )
            index = now.configurations.index(source) + 1
        new = replace(source, id=Configuration.new(name).id, name=name)
        column = self.complete_column(source.id)
        operands = self._optimization.get_operands()
        self.edit(
            "Add configuration",
            now.add(new, column, index),
            operands=goals.copy_configuration(operands, source.id, new.id),
        )
        if len(now.configurations) >= MANY_CONFIGURATIONS and not self._warned_many:
            self._warned_many = True
            self._notify(
                "Many configurations",
                "info",
                sub_message="Results and optimization runs take longer with each one.",
            )
        return new.id

    def remove(self, configuration_id: str) -> bool:
        """Delete a configuration. With one left, the lens is a plain lens again.

        Args:
            configuration_id: The configuration. If it is the active one, its
                neighbour becomes active.
        """
        now = self.configurations
        if now.is_single:
            return self.refuse("Cannot delete it", "It is the only configuration.")
        if configuration_id != now.active_id:
            table = now.remove(configuration_id)
            operands = self._goals_without(configuration_id, table)
            self.edit("Delete configuration", table, operands=operands)
            return True
        if self.blocker:
            return self.refuse("Cannot delete it now", self.blocker)
        before = self.state()
        switched = self._switch(_other(now))
        if switched is None:
            return False
        table = switched[0].remove(configuration_id)
        operands = self._goals_without(configuration_id, table)
        self.commit(before, table, switched[1], operands)
        return True

    def _goals_without(
        self, configuration_id: str, table: ConfigurationSet
    ) -> list[dict]:
        """Return the goals for the table that is left after a deletion."""
        operands = self._optimization.get_operands()
        if table.is_single:
            return goals.collapse(operands, table.active_id)
        return goals.remove_configuration(operands, configuration_id)

    def move(self, configuration_id: str, step: int) -> None:
        """Move a configuration to the right, or to the left if negative."""
        now = self.configurations
        columns = now.configurations
        index = columns.index(now.configuration(configuration_id)) + step
        if 0 <= index < len(columns):
            self.edit("Move configuration", now.move(configuration_id, index))

    def update(self, configuration_id: str, **changes: Any) -> bool:
        """Change the name, the weight or whether a configuration is optimized.

        Args:
            configuration_id: The configuration.
            **changes: ``name``, ``weight`` or ``enabled``.
        """
        try:
            table = self.configurations.update(configuration_id, **changes)
        except ValueError as error:
            return self.refuse("Not changed", str(error))
        self.edit("Edit configuration", table)
        return True

    # ------------------------------------------------------------------
    # Edits
    # ------------------------------------------------------------------

    def state(self) -> dict:
        """Capture lens and setup before an edit that changes both.

        The document captures the setup of a plain edit only when the edit is
        committed, which is too late if the edit has changed the table as well.
        """
        return {
            "optic": self._document.capture(),
            "gui": self._document.gui_state.capture(),
        }

    def commit(
        self,
        before: dict,
        table: ConfigurationSet,
        variables: list[dict] | None = None,
        operands: list[dict] | None = None,
        category: str = "optical",
    ) -> None:
        """Record an edit of lens and table as one undo step.

        Args:
            before: The result of :meth:`state` before the edit.
            table: The new table; the lens already has its active column.
            variables: The new variables, None if they stay.
            operands: The new goals, None if they stay.
            category: See :meth:`Document.notify_change`.

        Raises:
            LinkError: If the pickups and solves cannot follow the edit, which
                is then undone.
        """
        self._install(table, variables, operands)
        self._document.commit(before, category)
        self.changed.emit()

    def edit(
        self,
        label: str,
        table: ConfigurationSet,
        variables: list[dict] | None = None,
        operands: list[dict] | None = None,
    ) -> None:
        """Make an edit that leaves the lens alone, as one undo step.

        Args:
            label: What the edit does.
            table: The new table.
            variables: The new variables, None if they stay.
            operands: The new goals, None if they stay.
        """
        with self._document.gui_state_edit(label):
            self._install(table, variables, operands)
        self.changed.emit()

    def _install(
        self,
        table: ConfigurationSet,
        variables: list[dict] | None = None,
        operands: list[dict] | None = None,
    ) -> None:
        self._section.configurations = table
        if variables == self._optimization.get_variables():
            variables = None
        if operands == self._optimization.get_operands():
            operands = None
        if variables is not None or operands is not None:
            self._optimization.replace_definitions(variables, operands)

    def refuse(self, message: str, reason: str) -> bool:
        """Tell the user why an edit was not made, and return False."""
        self._notify(message, "error", sub_message=reason)
        return False


def _unused(name: Callable[[int], str], used: set[str]) -> str:
    """Return the first of ``name(0)``, ``name(1)``, ... that is not in use."""
    number = 0
    while name(number) in used:
        number += 1
    return name(number)


def _other(table: ConfigurationSet) -> str:
    """Return the configuration beside the active one."""
    columns = table.configurations
    index = columns.index(table.active)
    return columns[index + 1 if index + 1 < len(columns) else index - 1].id
