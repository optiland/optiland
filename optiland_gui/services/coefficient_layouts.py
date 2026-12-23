"""How each coefficient layout is read, written, extended and shortened.

A surface descriptor names the layout of its coefficients
(:class:`~optiland.surfaces.factories.geometry_descriptors.CoefficientTerms`).
This module has one entry per layout in :data:`LAYOUTS`. It is pure logic (no
Qt) and works with both backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.surfaces.factories._geometry_seeds import _q2d_term_keys

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class Layout:
    """The operations on one way to store coefficients.

    Every operation takes the geometry and the name of the attribute that
    holds the coefficients.

    Attributes:
        indices: Lists the index of every term, in display order.
        read: ``read(geometry, attribute, index)`` returns one value.
        write: ``write(geometry, attribute, index, value)`` stores one value.
        grow: Adds a zero term, ``None`` if the size is fixed.
        shrink: Removes the last term, ``None`` if the size is fixed.
    """

    indices: Callable[[Any, str], list]
    read: Callable[[Any, str, Any], Any]
    write: Callable[[Any, str, Any, float], None]
    grow: Callable[[Any, str], None] | None = None
    shrink: Callable[[Any, str], None] | None = None


# ----------------------------------------------------------------------
# "list": a Python list; "array": a 1D array
# ----------------------------------------------------------------------


def _values(geometry: Any, attribute: str) -> list:
    """Return 1D coefficients as a list; a list is returned itself."""
    data = getattr(geometry, attribute)
    if isinstance(data, list):
        return data
    return [float(v) for v in be.to_numpy(be.atleast_1d(data))]


def _indices_1d(geometry: Any, attribute: str) -> list[int]:
    return list(range(len(_values(geometry, attribute))))


def _read_1d(geometry: Any, attribute: str, index: int) -> Any:
    data = _values(geometry, attribute)
    return data[index] if index < len(data) else 0.0


def _write_list(geometry: Any, attribute: str, index: int, value: float) -> None:
    data = getattr(geometry, attribute)
    if index >= len(data):  # an optimizer variable can leave an array here
        data.extend([0.0] * (index + 1 - len(data)))
    data[index] = float(value)


def _grow_list(geometry: Any, attribute: str) -> None:
    getattr(geometry, attribute).append(0.0)


def _shrink_list(geometry: Any, attribute: str) -> None:
    data = getattr(geometry, attribute)
    if data:
        data.pop()


def _write_array(geometry: Any, attribute: str, index: int, value: float) -> None:
    data = _values(geometry, attribute)
    data.extend([0.0] * (index + 1 - len(data)))
    data[index] = float(value)
    setattr(geometry, attribute, be.array(data))


def _grow_array(geometry: Any, attribute: str) -> None:
    setattr(geometry, attribute, be.array([*_values(geometry, attribute), 0.0]))


def _shrink_array(geometry: Any, attribute: str) -> None:
    setattr(geometry, attribute, be.array(_values(geometry, attribute)[:-1]))


# ----------------------------------------------------------------------
# "grid": a 2D array of polynomial orders
# ----------------------------------------------------------------------


def _grid(geometry: Any, attribute: str) -> Any:
    return be.to_numpy(be.atleast_2d(getattr(geometry, attribute)))


def _resized(array: Any, rows: int, cols: int) -> Any:
    """Copy *array* into a zero array of another size."""
    out = be.to_numpy(be.zeros((rows, cols)))
    rows, cols = min(rows, array.shape[0]), min(cols, array.shape[1])
    out[:rows, :cols] = array[:rows, :cols]
    return out


def _indices_2d(geometry: Any, attribute: str) -> list[tuple[int, int]]:
    rows, cols = _grid(geometry, attribute).shape
    return [(i, j) for i in range(rows) for j in range(cols)]


def _read_grid(geometry: Any, attribute: str, index: tuple[int, int]) -> Any:
    array = _grid(geometry, attribute)
    inside = index[0] < array.shape[0] and index[1] < array.shape[1]
    return array[index] if inside else 0.0


def _write_grid(
    geometry: Any, attribute: str, index: tuple[int, int], value: float
) -> None:
    array = _grid(geometry, attribute).astype(float)
    rows, cols = max(array.shape[0], index[0] + 1), max(array.shape[1], index[1] + 1)
    array = _resized(array, rows, cols)
    array[index] = float(value)
    setattr(geometry, attribute, be.array(array))


def _grow_grid(geometry: Any, attribute: str) -> None:
    array = _grid(geometry, attribute).astype(float)
    size = max(array.shape) + 1
    setattr(geometry, attribute, be.array(_resized(array, size, size)))


def _shrink_grid(geometry: Any, attribute: str) -> None:
    array = _grid(geometry, attribute).astype(float)
    size = max(max(array.shape) - 1, 0)
    if size == 0:
        setattr(geometry, attribute, be.zeros((1, 0)))
    else:
        setattr(geometry, attribute, be.array(_resized(array, size, size)))


# ----------------------------------------------------------------------
# "orders" and "q2d": dictionaries of Forbes terms
# ----------------------------------------------------------------------


def _q2d_order(key: tuple[str, int, int]) -> tuple[int, int, int]:
    """Sort key placing Q-2D terms in canonical order."""
    kind, m, n = key
    return (n, m, 0 if kind == "a" else 1)


def _indices_orders(geometry: Any, attribute: str) -> list[int]:
    return list(range(max(getattr(geometry, attribute), default=-1) + 1))


def _indices_q2d(geometry: Any, attribute: str) -> list[tuple[str, int, int]]:
    return sorted(getattr(geometry, attribute), key=_q2d_order)


def _read_term(geometry: Any, attribute: str, key: Any) -> Any:
    return getattr(geometry, attribute).get(key, 0.0)


def _write_term(geometry: Any, attribute: str, key: Any, value: float) -> None:
    # The Forbes dictionaries tell their geometry about every change.
    getattr(geometry, attribute)[key] = be.array(float(value))


def _grow_orders(geometry: Any, attribute: str) -> None:
    order = max(getattr(geometry, attribute), default=-1) + 1
    _write_term(geometry, attribute, order, 0.0)


def _grow_q2d(geometry: Any, attribute: str) -> None:
    terms = getattr(geometry, attribute)
    key = next(k for k in _q2d_term_keys(len(terms) + 1) if k not in terms)
    _write_term(geometry, attribute, key, 0.0)


def _shrink_terms(geometry: Any, attribute: str, order: Callable | None = None) -> None:
    terms = getattr(geometry, attribute)
    if terms:
        del terms[max(terms, key=order)]


def _shrink_q2d(geometry: Any, attribute: str) -> None:
    _shrink_terms(geometry, attribute, _q2d_order)


# ----------------------------------------------------------------------
# "fixed": a grid of heights, or a stack of x, y and z grids
# ----------------------------------------------------------------------


def _indices_fixed(geometry: Any, attribute: str) -> list[tuple[int, ...]]:
    data = getattr(geometry, attribute, None)
    if data is None:
        return []
    shape = be.to_numpy(be.atleast_2d(data)).shape
    heights = (2,) if len(shape) == 3 else ()
    return [(*heights, j, i) for j in range(shape[-2]) for i in range(shape[-1])]


def _read_fixed(geometry: Any, attribute: str, index: tuple[int, ...]) -> Any:
    return be.to_numpy(getattr(geometry, attribute))[index]


def _write_fixed(
    geometry: Any, attribute: str, index: tuple[int, ...], value: float
) -> None:
    array = be.to_numpy(getattr(geometry, attribute)).astype(float)
    array[index] = float(value)
    setattr(geometry, attribute, be.array(array))


#: The operations of every ``CoefficientTerms.layout``.
LAYOUTS: dict[str, Layout] = {
    "list": Layout(_indices_1d, _read_1d, _write_list, _grow_list, _shrink_list),
    "array": Layout(_indices_1d, _read_1d, _write_array, _grow_array, _shrink_array),
    "grid": Layout(_indices_2d, _read_grid, _write_grid, _grow_grid, _shrink_grid),
    "orders": Layout(
        _indices_orders, _read_term, _write_term, _grow_orders, _shrink_terms
    ),
    "q2d": Layout(_indices_q2d, _read_term, _write_term, _grow_q2d, _shrink_q2d),
    "fixed": Layout(_indices_fixed, _read_fixed, _write_fixed),
}
