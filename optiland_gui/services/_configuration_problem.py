"""One optimization problem over all configurations of a lens.

Runs in the calculation process. Every configuration is a lens of its own. A
shared variable writes its value to all of them, so it is one variable for the
solver, while a free cell of the table is a variable of one lens only.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from optiland.optimization import OptimizationProblem
from optiland.optimization.variable import Variable, VariableManager
from optiland_gui.configurations import goals
from optiland_gui.configurations.model import ConfigurationSet
from optiland_gui.configurations.parameters import (
    apply_column,
    find_parameter,
    same_variable,
    usable_parameter,
)

from ._optimization_inputs import add_operands, variable_arguments

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from optiland.optic import Optic
    from optiland_gui.configurations.model import ParameterKey

    from .job_records import OpticSnapshot

logger = logging.getLogger(__name__)

#: Minimum seconds between merits per configuration; each costs an evaluation.
MERITS_INTERVAL = 0.5


class SharedVariable(Variable):
    """A variable of one lens that also writes its value to other lenses.

    Copying in ``update`` and not when the optics are updated keeps the lenses
    equal at every moment, also when a caller sets variables without an update.

    Args:
        lead: The registered variable, which gives the value and the bounds.
        copies: The same variable of the other lenses.
    """

    def __init__(self, lead: Variable, copies: Iterable[Variable]) -> None:
        self._copies = tuple(copies)
        super().__init__(
            lead.optic,
            lead.type,
            lead.min_val,
            lead.max_val,
            lead.scaler,
            **lead.kwargs,
        )

    def update(self, new_value: Any) -> None:
        """Write a scaled value to every lens."""
        super().update(new_value)
        for copy in self._copies:
            copy.update(new_value)

    def release_graph(self) -> None:
        """Drop the autograd graph of the last update in every lens."""
        super().release_graph()
        for copy in self._copies:
            copy.release_graph()


class ConfigurationProblem(OptimizationProblem):
    """The sum of the merits of several configurations of one lens.

    Args:
        lenses: The lens of each configuration id. The active one comes first.
    """

    def __init__(self, lenses: Mapping[str, Optic]) -> None:
        super().__init__()
        self._lenses = dict(lenses)
        self._parts: dict[str, OptimizationProblem] = {}

    def add_definition(self, definition: dict) -> None:
        """Add a variable definition.

        Args:
            definition: As in the optimization setup, with the additional entry
                ``"configuration"``: the id of the lens that it changes, or None
                if the value is shared.
        """
        owner = definition["configuration"]
        if owner is not None:
            self._add_to(self._lenses[owner], definition)
            return
        lead, *others = self._lenses.values()
        self._add_to(lead, definition)
        # The manager also removes a pickup that would overwrite the variable.
        copies = VariableManager()
        for lens in others:
            arguments = variable_arguments(lens, definition)
            copies.add(lens, definition["type"], **arguments)
        self.variables[-1] = SharedVariable(self.variables[-1], list(copies))

    def _add_to(self, lens: Optic, definition: dict) -> None:
        arguments = variable_arguments(lens, definition)
        self.add_variable(lens, definition["type"], **arguments)

    def add_goals(self, configuration_id: str, operands: list[dict], metadata: dict):
        """Add the goals of one configuration.

        Args:
            configuration_id: The configuration.
            operands: Its goals, already resolved for it.
            metadata: The operand metadata of the optimization service.
        """
        lens = self._lenses[configuration_id]
        add_operands(self, lens, operands, metadata)
        if operands:
            # A problem of its own keeps the merit of one configuration
            # readable when another cannot be traced.
            part = self._parts[configuration_id] = OptimizationProblem()
            add_operands(part, lens, operands, metadata)

    def configuration_merits(self) -> dict[str, float | None]:
        """Return the merit of each configuration that has goals.

        Returns:
            The root sum of squares by id, None if it cannot be computed. The
            squares add up to the square of the merit of the problem.
        """
        return {name: _finite_merit(part) for name, part in self._parts.items()}


def _finite_merit(problem: OptimizationProblem) -> float | None:
    try:
        merit = float(problem.rss())
    except Exception:
        logger.debug("No merit of this configuration.", exc_info=True)
        return None
    return merit if math.isfinite(merit) else None


@dataclass(frozen=True)
class RunScope:
    """Which variables and goals take part in a joint run.

    Attributes:
        active_only: Leave out the goals and variables of the inactive
            configurations.
        own_only: Leave out the shared variables.
    """

    active_only: bool = False
    own_only: bool = False


@dataclass
class JointRun:
    """What the optimization job needs to run over several configurations.

    Attributes:
        problem: The joint problem.
        definitions: Its variable definitions, in problem order.
        optic: The lens of the active configuration.
    """

    problem: ConfigurationProblem
    definitions: list[dict]
    optic: Optic
    _configurations: ConfigurationSet
    _lenses: Mapping[str, Optic]
    _initial_merits: dict = field(default_factory=dict, init=False)
    _last_report: float = field(default=-math.inf, init=False)

    def begin(self) -> None:
        """Record the merits of the starting design."""
        self._initial_merits = self.problem.configuration_merits()

    def report(self, details: dict, now: float) -> None:
        """Add the merits of an accepted design to a progress message.

        Args:
            details: The progress details, changed in place. They stay as they
                are if the last merits are recent.
            now: Present ``time.monotonic()``.
        """
        if now - self._last_report < MERITS_INTERVAL:
            return
        self._last_report = now
        # Accepted values alone do not move the pickups and solves.
        self.problem.update_optics()
        details["configuration_merits"] = self.problem.configuration_merits()

    def results(self) -> dict:
        """Return what a joint run adds to the result of the job."""
        return {
            "configurations": self.solved_set(),
            "configuration_merits": {
                "initial": self._initial_merits,
                "final": self.problem.configuration_merits(),
            },
        }

    def solved_set(self) -> dict:
        """Return the table with the present values of the free cells.

        All other cells stay exactly as they were. The active configuration has
        no cells: its values are in :attr:`optic`.
        """
        solved = self._configurations
        for configuration_id, lens in self._lenses.items():
            if configuration_id == solved.active_id:
                continue
            for key, cell in solved.column(configuration_id).items():
                parameter = find_parameter(lens, key)
                if parameter is not None and _is_free(
                    self.definitions, configuration_id, parameter.variable()
                ):
                    new = replace(cell, value=parameter.read(lens))
                    solved = solved.set_cell(key, configuration_id, new)
        return solved.to_dict()

    def failure_hint(self) -> str:
        """Name the configurations without a finite merit, for an error message."""
        names = [
            self._configurations.configuration(i).name
            for i, merit in self.problem.configuration_merits().items()
            if merit is None
        ]
        return f" Check configuration {', '.join(names)}." if names else ""


def _is_free(
    definitions: list[dict], configuration_id: str, variable: dict | None
) -> bool:
    return variable is not None and any(
        d["configuration"] == configuration_id and same_variable(d, variable)
        for d in definitions
    )


def plan_variables(
    optic: Optic,
    configurations: ConfigurationSet,
    variables: list[dict],
    scope: RunScope,
) -> list[dict]:
    """List the variables of a joint run: shared ones first, then by column.

    Args:
        optic: The lens of the active configuration.
        configurations: The table.
        variables: The variable definitions of the optimization setup. They
            describe the active configuration.
        scope: Which variables to list.

    Returns:
        Copies of the definitions with the additional entry ``"configuration"``,
        which is None for a shared variable.
    """
    rows = {}
    for key in configurations.keys:
        parameter = find_parameter(optic, key)
        if parameter is not None and parameter.variable() is not None:
            rows[key] = parameter.variable()
    shared, own = [], {}
    for definition in variables:
        key = next((k for k, v in rows.items() if same_variable(v, definition)), None)
        if key is not None:
            own[key] = {**definition, "configuration": configurations.active_id}
        elif not scope.own_only:
            shared.append({**definition, "configuration": None})
    planned = shared
    for member in _members(configurations, scope):
        if member == configurations.active_id:
            planned += [own[key] for key in rows if key in own]
        else:
            planned += _free_cells(optic, configurations, member, rows)
    return planned


def _free_cells(
    optic: Optic,
    configurations: ConfigurationSet,
    configuration_id: str,
    rows: Mapping[ParameterKey, dict],
) -> list[dict]:
    """List the variables of an inactive configuration, in row order."""
    column = configurations.column(configuration_id)
    return [
        {
            **variable,
            "min_val": column[key].freedom.min_val,
            "max_val": column[key].freedom.max_val,
            "configuration": configuration_id,
        }
        for key, variable in rows.items()
        if column[key].freedom is not None
        and usable_parameter(optic, key)[0] is not None
    ]


def _members(configurations: ConfigurationSet, scope: RunScope) -> list[str]:
    """Return the ids of the configurations whose goals count."""
    if scope.active_only:
        return [configurations.active_id]
    return [c.id for c in configurations.configurations if c.enabled]


def configuration_lens(
    snapshot: OpticSnapshot, configurations: ConfigurationSet, configuration_id: str
) -> Optic:
    """Build the lens of one configuration.

    Args:
        snapshot: The lens of the active configuration.
        configurations: The table.
        configuration_id: The configuration.

    Raises:
        ValueError: If the lens refuses a value of the configuration.
    """
    lens = snapshot.restore()
    if configuration_id == configurations.active_id:
        return lens
    try:
        apply_column(lens, configurations.column(configuration_id))
    except Exception as error:
        name = configurations.configuration(configuration_id).name
        raise ValueError(f"Configuration {name} cannot be built: {error}") from error
    return lens


def build_joint_run(snapshot: OpticSnapshot, parameters: dict) -> JointRun:
    """Build the joint problem of an optimization job.

    Args:
        snapshot: The lens of the active configuration.
        parameters: The job parameters. The entry ``"configurations"`` holds
            the table as ``"set"`` and the options ``"active_only"`` and
            ``"own_only"``.

    Raises:
        ValueError: If the job cannot run, with the reason for the user.
    """
    options = parameters["configurations"]
    configurations = ConfigurationSet.from_dict(options["set"])
    scope = RunScope(bool(options.get("active_only")), bool(options.get("own_only")))
    if any(v["type"] == "material" for v in parameters["variables"]):
        raise ValueError("Glass variables cannot be optimized over configurations.")
    members = _members(configurations, scope)
    if not members:
        raise ValueError("No configuration is included in the optimization.")
    # The active lens leads, included or not, because it is the document.
    ids = dict.fromkeys([configurations.active_id, *members])
    lenses = {i: configuration_lens(snapshot, configurations, i) for i in ids}
    active = lenses[configurations.active_id]
    definitions = plan_variables(active, configurations, parameters["variables"], scope)
    problem = ConfigurationProblem(lenses)
    for definition in definitions:
        problem.add_definition(definition)
    for member in members:
        configuration = configurations.configuration(member)
        resolved = (goals.resolve(o, configuration) for o in parameters["operands"])
        problem.add_goals(
            member,
            [goal for goal in resolved if goal is not None],
            parameters["operand_metadata"],
        )
    if not definitions:
        raise ValueError("No value is free in the configurations to optimize.")
    if not len(problem.operands):
        raise ValueError("No goal is on in the configurations to optimize.")
    return JointRun(problem, definitions, active, configurations, lenses)
