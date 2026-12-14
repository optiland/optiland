"""GUI-side model of a tolerancing problem.

Pure data, with no Qt dependency, so that the setup can be saved in a lens
file, undone, and rebuilt in the tolerancing worker process.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any, NamedTuple

from optiland.tolerancing import Tolerancing

SOURCES = ("manual", "table", "drawing", "inverse")
DISTRIBUTIONS = ("normal", "uniform", "parabolic", "end_point")
LIMIT_OPERATORS = ("<=", "<", ">=", ">")
ELEMENT_TYPES = ("element_decenter", "element_tilt", "element_roll")

#: Keys of a row target (or compensator kwargs) that hold a surface number.
_SURFACE_KEYS = ("surface_number", "adjust")


def new_uid() -> str:
    """Return a new identifier for a row, criterion or compensator."""
    return uuid.uuid4().hex


@dataclass
class ToleranceRow:
    """One tolerance of the setup.

    Attributes:
        uid: Stable identifier.
        type: A ``tolerance_registry`` key.
        target: Keyword arguments of the tolerance type, naming its target.
        minus: Lower limit in core units, signed.
        plus: Upper limit in core units, signed.
        distribution: One of ``DISTRIBUTIONS``.
        enabled: Whether the row takes part in a run.
        source: One of ``SOURCES``.
        source_name: Name of the table or drawing the row came from.
        edited: True once a user edits a bulk-sourced row.
    """

    uid: str
    type: str
    target: dict
    minus: float
    plus: float
    distribution: str = "normal"
    enabled: bool = True
    source: str = "manual"
    source_name: str = ""
    edited: bool = False


@dataclass
class Criterion:
    """A performance criterion.

    Attributes:
        uid: Stable identifier.
        operand_type: An optimization operand registry key.
        input_data: Operand input data without the optic.
        label: Display name.
        limit_op: One of ``LIMIT_OPERATORS``; None means not judged.
        limit: Yield limit.
        budget: Allowed absolute change for inverse sensitivity.
        enabled: Whether the criterion takes part in a run.
    """

    uid: str
    operand_type: str
    input_data: dict
    label: str = ""
    limit_op: str | None = None
    limit: float | None = None
    budget: float | None = None
    enabled: bool = True


@dataclass
class Compensator:
    """An optimizer compensator.

    Attributes:
        uid: Stable identifier.
        variable_type: An optimization variable type.
        kwargs: Variable arguments, such as ``surface_number``.
        min_val: Lower bound.
        max_val: Upper bound.
        enabled: Whether the compensator takes part in a run.
    """

    uid: str
    variable_type: str
    kwargs: dict
    min_val: float | None = None
    max_val: float | None = None
    enabled: bool = True


@dataclass
class MonteCarloSettings:
    """Monte Carlo run settings.

    Attributes:
        trials: Number of trials, 10 to 100 000.
        seed: Random seed; None draws one at run time.
        workers: Worker processes.
    """

    trials: int = 200
    seed: int | None = None
    workers: int = 1


def _build(cls: type, data: Any, required: tuple[str, ...]) -> Any:
    """Construct a dataclass from a dict, ignoring unknown keys.

    Args:
        cls: The dataclass.
        data: The serialized object.
        required: Names that must be present.

    Returns:
        The new instance.

    Raises:
        ValueError: If ``data`` is not a dict or lacks a required key.
        TypeError: If a value has the wrong type.
    """
    if not isinstance(data, Mapping):
        raise ValueError("not a mapping")
    missing = [name for name in required if name not in data]
    if missing:
        raise ValueError(f"missing {', '.join(missing)}")
    known = {f.name for f in fields(cls)}
    return cls(**{key: value for key, value in data.items() if key in known})


def _parse_row(data: Any) -> ToleranceRow:
    row = _build(ToleranceRow, data, ("uid", "type", "target", "minus", "plus"))
    if not isinstance(row.type, str) or not isinstance(row.target, Mapping):
        raise TypeError("type must be a string and target a mapping")
    row.target = dict(row.target)
    row.minus, row.plus = float(row.minus), float(row.plus)
    return row


def _parse_criterion(data: Any) -> Criterion:
    criterion = _build(Criterion, data, ("uid", "operand_type", "input_data"))
    criterion.input_data = dict(criterion.input_data)
    for name in ("limit", "budget"):
        value = getattr(criterion, name)
        setattr(criterion, name, None if value is None else float(value))
    return criterion


def _parse_compensator(data: Any) -> Compensator:
    compensator = _build(Compensator, data, ("uid", "variable_type", "kwargs"))
    compensator.kwargs = dict(compensator.kwargs)
    return compensator


def _parse_mc(data: Any, warnings: list[str]) -> MonteCarloSettings:
    """Read Monte Carlo settings, keeping defaults for wrongly typed values."""
    settings = _build(MonteCarloSettings, data, ())
    default = MonteCarloSettings()
    for name in ("trials", "seed", "workers"):
        value = getattr(settings, name)
        if type(value) is int or (name == "seed" and value is None):
            continue
        setattr(settings, name, getattr(default, name))
        warnings.append(f"Ignored bad Monte Carlo {name}")
    return settings


def _is_surface_key(key: str) -> bool:
    return key in _SURFACE_KEYS or key.endswith("_surface_idx")


def _remap_dict(data: dict, mapping: Mapping[int, int | None]) -> bool:
    """Remap the surface numbers of ``data`` in place.

    Returns:
        False if a referenced surface was deleted. A deleted ``adjust``
        surface only drops that key.
    """
    for key in [k for k in data if _is_surface_key(k)]:
        old = data[key]
        if old is None or old not in mapping:
            continue
        new = mapping[old]
        if new is not None:
            data[key] = new
        elif key == "adjust":
            del data[key]
        else:
            return False
    return True


def _remap_range(target: dict, mapping: Mapping[int, int | None]) -> bool:
    """Remap an element's ``first``/``last`` range in place.

    Returns:
        False if no surface of the range survives.
    """
    first, last = target.get("first"), target.get("last")
    if first is None or last is None:
        return True
    kept = [mapping.get(k, k) for k in range(first, last + 1)]
    kept = [k for k in kept if k is not None]
    if not kept:
        return False
    target["first"], target["last"] = min(kept), max(kept)
    return True


@dataclass
class ToleranceSetup:
    """The complete tolerancing setup of a lens.

    Attributes:
        rows: Tolerances.
        criteria: Performance criteria.
        compensators: Optimizer compensators.
        quick_focus: Whether quick focus runs on every trial.
        quick_focus_kwargs: Arguments of the quick focus compensator.
        compensator_method: ``"generic"`` or ``"least_squares"``.
        compensator_tol: Optimizer tolerance.
        test_wavelength: Default test wavelength of new form rows, in µm.
        mc: Monte Carlo settings.
        display_units: Column family to display unit key.
        load_warnings: Entries dropped by ``from_dict``; not serialized.
    """

    rows: list[ToleranceRow] = field(default_factory=list)
    criteria: list[Criterion] = field(default_factory=list)
    compensators: list[Compensator] = field(default_factory=list)
    quick_focus: bool = True
    quick_focus_kwargs: dict = field(default_factory=dict)
    compensator_method: str = "generic"
    compensator_tol: float = 1e-5
    test_wavelength: float = 0.6328
    mc: MonteCarloSettings = field(default_factory=MonteCarloSettings)
    display_units: dict[str, str] = field(default_factory=dict)
    load_warnings: list[str] = field(default_factory=list, compare=False)

    def to_dict(self) -> dict:
        """Return a JSON-serializable copy of the setup."""
        data = asdict(self)
        del data["load_warnings"]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> ToleranceSetup:
        """Restore a setup, ignoring unknown keys and dropping bad entries.

        Args:
            data: Output of ``to_dict``.

        Returns:
            The setup. ``load_warnings`` describes what was dropped.

        Raises:
            ValueError: If ``data`` is not a mapping.
        """
        if not isinstance(data, Mapping):
            raise ValueError("Tolerancing setup must be a mapping.")
        setup = cls()
        lists = (
            ("rows", _parse_row, "tolerance"),
            ("criteria", _parse_criterion, "criterion"),
            ("compensators", _parse_compensator, "compensator"),
        )
        for name, parse, noun in lists:
            entries = data.get(name) or []
            if not isinstance(entries, list):
                setup.load_warnings.append(f"Ignored {name}: not a list")
                continue
            for index, entry in enumerate(entries):
                try:
                    getattr(setup, name).append(parse(entry))
                except (TypeError, ValueError) as exc:
                    setup.load_warnings.append(f"Dropped {noun} {index + 1}: {exc}")

        if "quick_focus" in data:
            if isinstance(data["quick_focus"], bool):
                setup.quick_focus = data["quick_focus"]
            else:
                setup.load_warnings.append("Ignored bad quick_focus")
        scalars = {
            "quick_focus_kwargs": dict,
            "compensator_method": str,
            "compensator_tol": float,
            "test_wavelength": float,
            "display_units": dict,
        }
        for name, convert in scalars.items():
            if name in data:
                try:
                    setattr(setup, name, convert(data[name]))
                except (TypeError, ValueError):
                    setup.load_warnings.append(f"Ignored bad {name}")
        if "mc" in data:
            try:
                setup.mc = _parse_mc(data["mc"], setup.load_warnings)
            except (TypeError, ValueError):
                setup.load_warnings.append("Ignored bad Monte Carlo settings")
        return setup

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[ToleranceRow]:
        """Follow surfaces after they are inserted, deleted or moved.

        Compensators and criteria that reference a deleted surface are removed
        as well; compare the list lengths to report them.

        Args:
            mapping: Old surface number to new number, or None if deleted.
                Numbers that are absent are unchanged.

        Returns:
            The removed tolerance rows.
        """
        kept, removed = [], []
        for row in self.rows:
            target = dict(row.target)
            if _remap_range(target, mapping) and _remap_dict(target, mapping):
                row.target = target
                kept.append(row)
            else:
                removed.append(row)
        self.rows = kept

        for name, attribute in (
            ("compensators", "kwargs"),
            ("criteria", "input_data"),
        ):
            survivors = []
            for item in getattr(self, name):
                values = dict(getattr(item, attribute))
                if _remap_dict(values, mapping):
                    setattr(item, attribute, values)
                    survivors.append(item)
            setattr(self, name, survivors)
        return removed

    def fingerprint(self, *, budgets: bool = True) -> str:
        """Return a stable hash of everything that changes a run's numbers.

        Labels, limits used only for judging, sources, display units and the
        worker count are excluded.

        Args:
            budgets: Include the criterion budgets, which only inverse
                sensitivity uses.
        """
        rows = [
            [r.uid, r.type, r.target, r.minus, r.plus, r.distribution]
            for r in self.rows
            if r.enabled
        ]
        criteria = [
            [c.uid, c.operand_type, c.input_data, c.budget if budgets else None]
            for c in self.criteria
            if c.enabled
        ]
        compensators = [
            [c.uid, c.variable_type, c.kwargs, c.min_val, c.max_val]
            for c in self.compensators
            if c.enabled
        ]
        payload = {
            "rows": rows,
            "criteria": criteria,
            "compensators": compensators,
            "quick_focus": self.quick_focus_kwargs if self.quick_focus else None,
            "method": [self.compensator_method, self.compensator_tol],
            "mc": [self.mc.trials, self.mc.seed],
        }
        text = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


class BuildResult(NamedTuple):
    """A core tolerancing problem and how it maps back to the GUI setup.

    Attributes:
        tolerancing: The core problem.
        row_uids: Row uid per tolerance, in ``perturbations`` order.
        criterion_uids: Criterion uid per operand, in ``operands`` order.
        invalid: ``(row uid, reason)`` of rows the core rejected.
    """

    tolerancing: Tolerancing
    row_uids: list[str]
    criterion_uids: list[str]
    invalid: list[tuple[str, str]]


def _add_row(tolerancing: Tolerancing, row: ToleranceRow) -> None:
    if row.minus == 0 and row.plus == 0:
        raise ValueError("Both limits are zero.")
    tolerancing.add_tolerance(
        row.type,
        minus=row.minus,
        plus=row.plus,
        distribution=row.distribution,
        **row.target,
    )


def validate_row(optic: Any, row: ToleranceRow) -> str | None:
    """Return why a row cannot be run on ``optic``, or None if it can.

    The optic is only read.

    Args:
        optic: The lens.
        row: The tolerance.

    Returns:
        A human-readable reason, or None.
    """
    try:
        _add_row(Tolerancing(optic), row)
    except Exception as exc:  # any core rejection makes the row invalid
        return str(exc) or type(exc).__name__
    return None


def build_tolerancing(optic: Any, setup: ToleranceSetup) -> BuildResult:
    """Build the core tolerancing problem of a setup.

    Criteria targets are captured at the optic's current, nominal state.

    Args:
        optic: The nominal lens. Runs perturb it in place.
        setup: The GUI setup.

    Returns:
        The problem, the uid mappings and the rejected rows.
    """
    tolerancing = Tolerancing(
        optic, method=setup.compensator_method, tol=setup.compensator_tol
    )
    criterion_uids = []
    for criterion in setup.criteria:
        if not criterion.enabled:
            continue
        input_data = dict(criterion.input_data)
        if input_data.get("wavelength") == "primary":
            input_data["wavelength"] = optic.primary_wavelength
        tolerancing.add_operand(criterion.operand_type, {"optic": optic, **input_data})
        criterion_uids.append(criterion.uid)

    row_uids, invalid = [], []
    for row in setup.rows:
        if not row.enabled:
            continue
        try:
            _add_row(tolerancing, row)
        except Exception as exc:  # reported to the user, not fatal
            invalid.append((row.uid, str(exc) or type(exc).__name__))
        else:
            row_uids.append(row.uid)

    if setup.quick_focus:
        tolerancing.add_compensator("quick_focus", **setup.quick_focus_kwargs)
    for compensator in setup.compensators:
        if compensator.enabled:
            tolerancing.add_compensator(
                compensator.variable_type,
                min_val=compensator.min_val,
                max_val=compensator.max_val,
                **compensator.kwargs,
            )
    return BuildResult(tolerancing, row_uids, criterion_uids, invalid)
