"""Surface renumbering of tolerancing setup entries.

Used by :meth:`~optiland_gui.services.tolerancing_model.ToleranceSetup.remap_surfaces`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

#: Keys of a row target (or compensator kwargs) that hold a surface number.
_SURFACE_KEYS = ("surface_number", "adjust")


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
