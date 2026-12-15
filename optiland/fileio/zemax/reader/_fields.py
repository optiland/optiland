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
