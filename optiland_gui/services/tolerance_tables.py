"""Grade tables, targets and bulk merging for the tolerancing setup.

Everything here reads the optic and never changes it. Widgets are elsewhere;
only ``QSettings`` is used, to store the user's own tables.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optiland import backend as be
from optiland.materials.base import BaseMaterial
from optiland.tolerancing.presets import SCOPES
from optiland.tolerancing.registry import tolerance_registry

from .tolerancing_model import DISTRIBUTIONS, ELEMENT_TYPES, ToleranceRow, validate_row
from .tolerancing_units import UNITS, family_of

if TYPE_CHECKING:
    from collections.abc import Iterable

    from PySide6.QtCore import QSettings

    from .tolerancing_model import ToleranceSetup

EXAMPLE_TABLES_PATH = (
    Path(__file__).resolve().parent.parent
    / "resources"
    / "tolerancing"
    / "example_tables.json"
)
USER_TABLES_KEY = "Tolerancing/UserTables"

#: Tolerance type to the name shown in the UI, in menu order.
TYPE_LABELS: dict[str, str] = {
    "radius": "Radius",
    "fringes": "Power (fringes)",
    "irregularity": "Irregularity",
    "conic": "Conic",
    "thickness": "Thickness",
    "index": "Index",
    "abbe": "Abbe number",
    "surface_tilt": "Surface tilt",
    "surface_decenter": "Surface decenter",
    "element_tilt": "Element tilt",
    "element_decenter": "Element decenter",
    "element_roll": "Element roll",
}

_PER_AXIS = {"surface_decenter", "surface_tilt", "element_decenter", "element_tilt"}
_TARGET_KEYS = ("surface_number", "first", "last", "axis", "kind")
_ENTRY_KEYS = {"limit", "minus", "plus", "distribution", "display_unit"}


# ----------------------------------------------------------------------
# Lens geometry (read only)
# ----------------------------------------------------------------------
def _scalar(value: Any) -> float:
    return float(be.to_numpy(value).ravel()[0])


def _primary_wavelength(optic: Any) -> float:
    return _scalar(optic.wavelengths.primary_wavelength.value)


def is_air(material: Any, wavelength: float) -> bool:
    """Return whether a medium does not refract.

    Args:
        material: A material.
        wavelength: Wavelength in µm.
    """
    return abs(_scalar(material.n(wavelength)) - 1.0) < 1e-9


def material_name(surface: Any, wavelength: float) -> str:
    """Return a short name of the medium after a surface.

    Args:
        surface: A surface.
        wavelength: Wavelength in µm.
    """
    material = surface.material_post
    if is_air(material, wavelength):
        return "air"
    name = getattr(material, "name", None)
    return str(name) if name else f"n={_scalar(material.n(wavelength)):.3f}"


def _glass_after(optic: Any, wavelength: float) -> list[int]:
    surfaces = optic.surfaces
    return [
        k
        for k in range(1, surfaces.num_surfaces - 1)
        if not is_air(surfaces[k].material_post, wavelength)
    ]


def optical_surfaces(optic: Any) -> list[int]:
    """Return the refracting or reflecting surface numbers.

    Args:
        optic: The lens.
    """
    wavelength = _primary_wavelength(optic)
    surfaces = optic.surfaces
    numbers = []
    for k in range(1, surfaces.num_surfaces - 1):
        surface = surfaces[k]
        reflective = getattr(surface.interaction_model, "is_reflective", False)
        step = _scalar(surface.material_pre.n(wavelength)) - _scalar(
            surface.material_post.n(wavelength)
        )
        if reflective or abs(step) > 1e-12:
            numbers.append(k)
    return numbers


def elements(optic: Any) -> list[tuple[int, int]]:
    """Return ``(first, last)`` of each run of surfaces with glass between.

    Args:
        optic: The lens.
    """
    glass = set(_glass_after(optic, _primary_wavelength(optic)))
    runs, first = [], None
    for k in range(1, optic.surfaces.num_surfaces - 1):
        if k in glass and first is None:
            first = k
        elif k not in glass and first is not None:
            runs.append((first, k))
            first = None
    return runs


def valid_targets(optic: Any, tolerance_type: str) -> list[tuple[str, dict]]:
    """Return the targets a tolerance type can be added to.

    Args:
        optic: The lens.
        tolerance_type: A tolerance registry key.

    Returns:
        ``(label, target keyword arguments)`` pairs.
    """
    scope = SCOPES.get(tolerance_type)
    if scope == "element":
        bases = [{"first": a, "last": b} for a, b in elements(optic)]
    elif scope == "glass":
        bases = [
            {"surface_number": k}
            for k in _glass_after(optic, _primary_wavelength(optic))
        ]
    elif scope == "gap":
        optical = set(optical_surfaces(optic))
        bases = [
            {"surface_number": k}
            for k in range(1, optic.surfaces.num_surfaces - 1)
            if k in optical or k + 1 in optical
        ]
    elif scope == "surface":
        numbers = optical_surfaces(optic)
        if tolerance_type in ("radius", "conic"):
            numbers = [
                k
                for k in numbers
                if math.isfinite(_scalar(optic.surfaces[k].geometry.radius))
            ]
        bases = [{"surface_number": k} for k in numbers]
    else:
        return []
    axes = ("x", "y") if tolerance_type in _PER_AXIS else (None,)
    result = []
    for base in bases:
        for axis in axes:
            target = dict(base) if axis is None else {**base, "axis": axis}
            result.append((target_label(target), target))
    return result


def target_label(target: dict) -> str:
    """Return e.g. ``"S3"``, ``"S2–4"`` or ``"S3 · x"``.

    Args:
        target: Target keyword arguments of a row.
    """
    if "first" in target:
        text = f"S{target['first']}–{target.get('last')}"
    else:
        text = f"S{target.get('surface_number', '?')}"
    return f"{text} · {target['axis']}" if target.get("axis") else text


def group_of(target: dict) -> tuple[int, int]:
    """Return the ``(first, last)`` surfaces a row is grouped under.

    Args:
        target: Target keyword arguments of a row.
    """
    if "first" in target:
        return int(target["first"]), int(target.get("last", target["first"]))
    number = int(target.get("surface_number", -1))
    return number, number


def group_title(optic: Any, group: tuple[int, int], count: int) -> str:
    """Return a group header such as ``"S3 · N-BK7 · 4 tolerances"``.

    Args:
        optic: The lens.
        group: ``(first, last)`` surface numbers.
        count: Number of rows in the group.
    """
    first, last = group
    name = f"S{first}" if first == last else f"S{first}–{last}"
    parts = [name]
    try:
        wavelength = _primary_wavelength(optic)
        glasses = [
            material_name(optic.surfaces[k], wavelength)
            for k in range(first, max(last, first + 1))
        ]
        parts.append("/".join(dict.fromkeys(glasses)))
    except Exception:  # a row may point outside the lens
        pass
    parts.append(f"{count} tolerance{'s' if count != 1 else ''}")
    return " · ".join(parts)


def phase_of(tolerance_type: str) -> int:
    """Return the application phase of a type, for sorting.

    Args:
        tolerance_type: A tolerance registry key.
    """
    if tolerance_type not in tolerance_registry:
        return 99
    return int(tolerance_registry.get(tolerance_type).phase)


def nominal_value(optic: Any, row_type: str, target: dict) -> float | None:
    """Return the nominal a percentage unit refers to, if the type has one.

    Args:
        optic: The lens.
        row_type: A tolerance registry key.
        target: Target keyword arguments.

    Returns:
        The radius, thickness, index or Abbe number, or None.
    """
    try:
        surface = optic.surfaces[target["surface_number"]]
        if row_type == "radius":
            value = _scalar(surface.geometry.radius)
        elif row_type == "thickness":
            value = _scalar(surface.thickness)
        elif row_type == "abbe":
            value = _scalar(BaseMaterial._abbe_number(surface.material_post))
        elif row_type == "index":
            value = _scalar(surface.material_post.n(0.5875618))
        else:
            return None
    except Exception:  # no such target
        return None
    return value if math.isfinite(value) else None


def row_error(optic: Any, row: ToleranceRow) -> str | None:
    """Return why a row would be left out of a run, or None.

    Args:
        optic: The lens; only read.
        row: The tolerance.
    """
    if row.minus > row.plus:
        return "Lower limit exceeds the upper limit."
    if row.minus == 0 and row.plus == 0:
        return "Both limits are zero."
    try:
        wavelength = _primary_wavelength(optic)
        if row.type in ("index", "abbe"):
            number = row.target["surface_number"]
            if is_air(optic.surfaces[number].material_post, wavelength):
                return f"Surface S{number} is followed by air."
        if row.type in ELEMENT_TYPES:
            glass = set(_glass_after(optic, wavelength))
            if not glass & set(range(row.target["first"], row.target["last"])):
                return f"{target_label(row.target)} contains no glass."
    except Exception as exc:
        return f"Invalid target: {exc}"
    return validate_row(optic, row)


# ----------------------------------------------------------------------
# Grade tables
# ----------------------------------------------------------------------
@dataclass
class GradeTable:
    """A named table of tolerance sizes per type.

    Attributes:
        name: Table name.
        values: Type to a number (core units) or an entry dict with ``limit`` or
            ``minus``/``plus``, ``distribution`` and ``display_unit``. With a
            percentage ``display_unit`` the limits are percent of nominal.
        description: Free text.
        source: ``url``, ``publisher`` and ``accessed`` for example tables.
        builtin: True for the shipped examples, which cannot be edited.
    """

    name: str
    values: dict = field(default_factory=dict)
    description: str = ""
    source: dict | None = None
    builtin: bool = False

    def to_dict(self) -> dict:
        """Return the JSON form of the table."""
        data = {
            "name": self.name,
            "description": self.description,
            "values": dict(self.values),
        }
        if self.source:
            data["source"] = dict(self.source)
        return data

    @property
    def banner(self) -> str:
        """The warning shown before an example table is applied."""
        if not self.source:
            return ""
        return (
            "Example — replace with your vendor's values. Source: "
            f"{self.source.get('publisher', '?')}, accessed "
            f"{self.source.get('accessed', '?')}."
        )


def parse_table(data: Any, builtin: bool = False) -> GradeTable:
    """Validate and build a table from its JSON form.

    Args:
        data: ``{"name": ..., "values": {...}, ...}``.
        builtin: Whether it is a shipped example.

    Returns:
        The table.

    Raises:
        ValueError: If the data is not a usable table.
    """
    if not isinstance(data, dict) or not str(data.get("name", "")).strip():
        raise ValueError("A table needs a name.")
    values = data.get("values")
    if not isinstance(values, dict):
        raise ValueError("A table needs a 'values' mapping.")
    for name, entry in values.items():
        if name not in SCOPES:
            raise ValueError(f"Unknown tolerance type {name!r}.")
        if isinstance(entry, int | float):
            continue
        if not isinstance(entry, dict) or set(entry) - _ENTRY_KEYS:
            raise ValueError(f"Bad entry for {name!r}.")
        if "limit" not in entry and not {"minus", "plus"} <= set(entry):
            raise ValueError(f"Entry {name!r} needs 'limit' or 'minus' and 'plus'.")
        for key in ("limit", "minus", "plus"):
            if key in entry and not isinstance(entry[key], int | float):
                raise ValueError(f"Entry {name!r}: {key} must be a number.")
        if entry.get("distribution", "normal") not in DISTRIBUTIONS:
            raise ValueError(f"Entry {name!r}: unknown distribution.")
    source = data.get("source")
    return GradeTable(
        name=str(data["name"]).strip(),
        values=dict(values),
        description=str(data.get("description", "")),
        source=dict(source) if isinstance(source, dict) else None,
        builtin=builtin,
    )


def load_example_tables(path: Path = EXAMPLE_TABLES_PATH) -> list[GradeTable]:
    """Return the shipped example tables.

    Args:
        path: The JSON file.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    return [parse_table(entry, builtin=True) for entry in data["tables"]]


def load_user_tables(settings: QSettings) -> list[GradeTable]:
    """Return the user's tables, skipping unreadable ones.

    Args:
        settings: Where they are stored.
    """
    try:
        entries = json.loads(settings.value(USER_TABLES_KEY, "[]") or "[]")
    except (TypeError, ValueError):
        return []
    tables = []
    for entry in entries if isinstance(entries, list) else []:
        try:
            tables.append(parse_table(entry))
        except ValueError:
            continue
    return tables


def save_user_tables(settings: QSettings, tables: Iterable[GradeTable]) -> None:
    """Store the user's tables.

    Args:
        settings: Where to store them.
        tables: All user tables.
    """
    settings.setValue(USER_TABLES_KEY, json.dumps([t.to_dict() for t in tables]))


def prepare_table(values: dict) -> tuple[dict, dict[str, tuple[float, float]]]:
    """Split a table into what the core takes and the percentage entries.

    Percentage entries are expanded with a placeholder limit of 1 and scaled
    afterwards by ``scale_percent_rows``.

    Args:
        values: ``GradeTable.values``.

    Returns:
        ``(core table, type to (minus percent, plus percent))``.
    """
    core, percents = {}, {}
    for name, entry in values.items():
        if not isinstance(entry, dict):
            core[name] = float(entry)
            continue
        unit = entry.get("display_unit")
        clean = {k: v for k, v in entry.items() if k != "display_unit"}
        family = family_of(name)
        if any(u.of_nominal and u.key == unit for u in UNITS.get(family, ())):
            limit = clean.pop("limit", None)
            minus = clean.pop("minus", None if limit is None else -abs(limit))
            plus = clean.pop("plus", None if limit is None else abs(limit))
            percents[name] = (float(minus), float(plus))
            clean["limit"] = 1.0
        core[name] = clean
    return core, percents


def scale_percent_rows(
    rows: list[ToleranceRow],
    optic: Any,
    percents: dict[str, tuple[float, float]],
) -> tuple[list[ToleranceRow], list[str]]:
    """Turn placeholder limits into percentages of each row's nominal.

    Args:
        rows: Expanded rows.
        optic: The lens.
        percents: From ``prepare_table``.

    Returns:
        The rows and the descriptions of those skipped for lack of a nominal.
    """
    result, skipped = [], []
    for row in rows:
        if row.type not in percents:
            result.append(row)
            continue
        nominal = nominal_value(optic, row.type, row.target)
        if not nominal:
            skipped.append(
                f"{TYPE_LABELS.get(row.type, row.type)} "
                f"{target_label(row.target)}: no nominal value"
            )
            continue
        minus, plus = percents[row.type]
        scale = abs(nominal) / 100.0
        result.append(replace(row, minus=minus * scale, plus=plus * scale))
    return result, skipped


# ----------------------------------------------------------------------
# Bulk merge
# ----------------------------------------------------------------------
ADD, UPDATE, CONFLICT, UNCHANGED = "add", "update", "conflict", "unchanged"
BUCKETS = (ADD, UPDATE, CONFLICT, UNCHANGED)


def merge_key(row: ToleranceRow) -> tuple:
    """Return ``(type, normalized target)``.

    Args:
        row: A tolerance.
    """
    return row.type, tuple(
        (key, row.target[key])
        for key in _TARGET_KEYS
        if row.target.get(key) is not None
    )


@dataclass
class MergeEntry:
    """How one incoming row relates to the setup.

    Attributes:
        bucket: ``add``, ``update``, ``conflict`` or ``unchanged``.
        incoming: The new row.
        existing: The row already in the setup, if any.
        take_incoming: For conflicts, replace the existing limits.
    """

    bucket: str
    incoming: ToleranceRow
    existing: ToleranceRow | None = None
    take_incoming: bool = False


def _same_limits(a: ToleranceRow, b: ToleranceRow) -> bool:
    return (
        math.isclose(a.minus, b.minus, rel_tol=1e-9, abs_tol=1e-15)
        and math.isclose(a.plus, b.plus, rel_tol=1e-9, abs_tol=1e-15)
        and a.distribution == b.distribution
    )


def compute_merge(
    existing: list[ToleranceRow], incoming: list[ToleranceRow]
) -> list[MergeEntry]:
    """Classify incoming rows against the setup.

    A row is updated only if the existing one is unedited and of the same source
    kind; other differing rows are conflicts that default to keeping the user's.

    An incoming row that carries the uid of an existing one, as inverse limits
    do, is matched to that row even if another one has the same key.

    Args:
        existing: Rows of the setup.
        incoming: The bulk set; duplicates of one key keep the last.

    Returns:
        One entry per distinct incoming row or key, in incoming order.
    """
    by_uid = {row.uid: row for row in existing}
    by_key: dict[tuple, ToleranceRow] = {}
    for row in existing:
        by_key.setdefault(merge_key(row), row)
    unique = {row.uid if row.uid in by_uid else merge_key(row): row for row in incoming}
    entries = []
    for row in unique.values():
        old = by_uid.get(row.uid) or by_key.get(merge_key(row))
        if old is None:
            entries.append(MergeEntry(ADD, row))
        elif _same_limits(old, row):
            entries.append(MergeEntry(UNCHANGED, row, old))
        elif old.source == row.source and old.source != "manual" and not old.edited:
            entries.append(MergeEntry(UPDATE, row, old))
        else:
            entries.append(MergeEntry(CONFLICT, row, old))
    return entries


def rows_missing_from(
    existing: list[ToleranceRow],
    entries: list[MergeEntry],
    source: str,
    source_name: str,
) -> list[ToleranceRow]:
    """Return rows of the previous same source that the new set lacks.

    Args:
        existing: Rows of the setup.
        entries: From ``compute_merge``.
        source: Source kind of the new set.
        source_name: Table or drawing name of the new set.
    """
    keys = {merge_key(entry.incoming) for entry in entries}
    return [
        row
        for row in existing
        if row.source == source
        and row.source_name == source_name
        and merge_key(row) not in keys
    ]


def apply_merge(
    setup: ToleranceSetup,
    entries: list[MergeEntry],
    source: str,
    source_name: str,
    remove_missing: bool = False,
) -> None:
    """Apply a reviewed merge to a setup in place.

    Args:
        setup: The setup to change.
        entries: From ``compute_merge``; rows are matched again by uid.
        source: Source kind of the new set.
        source_name: Table or drawing name of the new set.
        remove_missing: Also drop rows of the previous same source that are
            not in this set.
    """
    if remove_missing:
        gone = {
            r.uid for r in rows_missing_from(setup.rows, entries, source, source_name)
        }
        setup.rows = [r for r in setup.rows if r.uid not in gone]
    current = {row.uid: row for row in setup.rows}
    for entry in entries:
        new = entry.incoming
        if entry.bucket == ADD:
            setup.rows.append(replace(new, target=dict(new.target)))
            continue
        take = entry.bucket == UPDATE or (
            entry.bucket == CONFLICT and entry.take_incoming
        )
        row = current.get(entry.existing.uid)
        if take and row is not None:
            row.minus, row.plus = new.minus, new.plus
            row.distribution = new.distribution
            row.source, row.source_name = source, source_name
            row.edited = False
