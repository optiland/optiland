"""Bulk merging of tolerance rows into a setup.

Re-exported by :mod:`optiland_gui.services.tolerance_tables`. Pure data
operations on :class:`~optiland_gui.services.tolerancing_model.ToleranceRow`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tolerancing_model import ToleranceRow, ToleranceSetup

_TARGET_KEYS = ("surface_number", "first", "last", "axis", "kind")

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
