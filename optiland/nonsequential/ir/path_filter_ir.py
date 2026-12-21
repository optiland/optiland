"""PathFilterIR -- a detector path filter as plain data.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PathFilterOp = Literal[
    "ghost_order",
    "reflected_at",
    "scattered_at",
    "hit",
    "overflowed",
    "exact",
    "and",
    "or",
    "not",
]


@dataclass(frozen=True)
class PathFilterIR:
    """One node of a path-filter expression tree.

    Component names are already resolved to primitive ids, so a backend needs
    nothing but this tree and the per-ray signature.

    Attributes:
        op: Node type. ``"and"``, ``"or"`` and ``"not"`` combine
            ``operands``; every other op is a leaf test.
        operands: Child nodes of a combinator.
        primitive_ids: Primitives a ``"reflected_at"``, ``"scattered_at"`` or
            ``"hit"`` leaf matches. ``None`` means any primitive.
        min_order: Smallest number of Fresnel reflections accepted by a
            ``"ghost_order"`` leaf.
        max_order: Largest number accepted, or ``None`` for no upper bound.
        events: Full event-code list required by an ``"exact"`` leaf; empty
            matches the nominal path.
    """

    op: PathFilterOp
    operands: tuple[PathFilterIR, ...] = ()
    primitive_ids: tuple[int, ...] | None = None
    min_order: int = 0
    max_order: int | None = None
    events: tuple[int, ...] = ()
