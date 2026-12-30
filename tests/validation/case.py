"""The record that describes one validation case, and the registry of them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

KINDS = {
    "exact": "Closed form",
    "independent": "Independent calculation",
    "published": "Published value",
    "commercial": "Commercial tool",
}

CASES: list[Case] = []


@dataclass(frozen=True)
class Case:
    """One comparison between Optiland and an outside reference.

    Attributes:
        name: Unique identifier, used as the test ID.
        area: Heading the case is listed under in the documentation.
        kind: Key of ``KINDS``: where the reference comes from.
        quantity: What is compared, in one line.
        source: Citation for the reference.
        tolerance: Largest allowed absolute error, in ``unit``.
        why: What sets the tolerance.
        unit: Unit of the error; empty if dimensionless.
        evaluate: Returns ``(optiland, reference)``.
        backends: Backends the case applies to.
    """

    name: str
    area: str
    kind: str
    quantity: str
    source: str
    tolerance: float
    why: str
    unit: str
    evaluate: Callable[[], tuple]
    backends: tuple[str, ...] = ("numpy", "torch")

    def error(self) -> float:
        """Largest absolute difference between Optiland and the reference."""
        actual, expected = (np.asarray(v, dtype=float) for v in self.evaluate())
        if actual.shape != expected.shape:
            raise ValueError(f"{self.name}: {actual.shape} against {expected.shape}")
        # A NaN on either side must fail, so do not use a NaN-ignoring maximum.
        return float(np.max(np.abs(actual - expected)))


def case(**fields) -> Callable:
    """Register the decorated function as the ``evaluate`` of a new case."""

    def register(evaluate: Callable[[], tuple]) -> Callable[[], tuple]:
        if fields["kind"] not in KINDS:
            raise ValueError(f"Unknown kind {fields['kind']!r}")
        CASES.append(Case(name=evaluate.__name__, evaluate=evaluate, **fields))
        return evaluate

    return register
