"""Zemax field finalization

Deduplicates and orders the field columns read from a .zmx file.

Kramer Harrison, 2024
"""

from __future__ import annotations

from typing import Any

_COLUMN_KEYS = (
    "weights",
    "vignette_decenter_x",
    "vignette_decenter_y",
    "vignette_compress_x",
    "vignette_compress_y",
    "vignette_tangent_angle",
)


def publish_fields(
    fields: dict[str, Any],
    raw_fields: dict[str, list[float]],
    declared_count: int | None,
) -> None:
    """Populate ``fields`` from bounded ``raw_fields`` columns."""
    for key, values in raw_fields.items():
        fields[key] = values[:declared_count]
    num_fields = max(
        (len(fields[axis]) for axis in ("x", "y") if axis in raw_fields),
        default=1,
    )
    if declared_count is not None:
        num_fields = min(num_fields, declared_count)
    for axis in ("x", "y"):
        if axis not in raw_fields:
            fields[axis] = [0.0] * num_fields
    fields["num_fields"] = num_fields if declared_count is None else declared_count


def finalize_fields(fields: dict[str, Any], declared_count: int | None) -> None:
    """Deduplicate fields by (x, y) and sort them by y-coordinate, in place.

    Args:
        fields: The field columns of the data model.
        declared_count: The field count declared in the file, or None. If
            None, ``num_fields`` is set to the number of remaining fields.
    """
    if "x" not in fields or "y" not in fields:
        return

    keys = ["x", "y"] + [extra for extra in _COLUMN_KEYS if extra in fields]
    zipped = list(zip(*(fields[k] for k in keys), strict=False))

    seen = set()
    unique = []
    for item in zipped:
        xy = item[:2]
        if xy not in seen:
            seen.add(xy)
            unique.append(item)

    sorted_items = sorted(unique, key=lambda it: it[1])

    if sorted_items:
        unzipped = list(zip(*sorted_items, strict=False))
        for i, k in enumerate(keys):
            fields[k] = list(unzipped[i])
    if declared_count is None:
        fields["num_fields"] = len(fields["x"])


def publish_wavelengths(
    wavelengths: dict[str, Any],
    wavelength_slots: dict[int, tuple[float, float]],
    declared_count: int | None,
    primary_slot: int | None,
) -> None:
    """Populate ``wavelengths`` from active ``wavelength_slots``."""
    slots = [
        slot
        for slot in sorted(wavelength_slots)
        if declared_count is None or slot <= declared_count
    ]
    wavelengths["data"] = [wavelength_slots[slot][0] for slot in slots]
    wavelengths["weights"] = [wavelength_slots[slot][1] for slot in slots]
    wavelengths["num_wavelengths"] = (
        len(slots) if declared_count is None else declared_count
    )
    if primary_slot is not None:
        # A missing slot must not alias another record when holes compact.
        wavelengths["primary_index"] = (
            slots.index(primary_slot) if primary_slot in slots else None
        )
