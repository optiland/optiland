"""Projections of the as-built merit: piston, tilt and compensators.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.tolerancing._as_built_checks import to_numpy

if TYPE_CHECKING:
    from optiland._types import BEArray

# A compensator is dropped if less than this fraction of its effect is left
# after piston, tilt and the other compensators are removed.
_RANK_TOL = 1e-6

# Smallest spread of the ray directions at the image in one group. Parallel rays
# have no focus, and piston and tilt cannot be told apart.
MIN_TILT = 1e-6


class PistonTilt:
    """Removes piston and tilt from the rays of each group.

    Failed rays get no weight and a value of 0. A group in which all rays fail,
    or all are parallel, does not disturb the others.

    Args:
        weights: Quadrature weights of the rays of one group.
        tilts: Two functions of the ray whose combinations are the tilts.
        valid: Which rays take part, for all groups side by side.
    """

    def __init__(
        self, weights: BEArray, tilts: tuple[BEArray, BEArray], valid: BEArray
    ) -> None:
        self._shape = (be.size(valid) // be.size(weights), be.size(weights))
        self._valid = valid
        weights = be.where(self._split(valid), weights, 0.0 * weights)
        self._root = be.sqrt(weights)
        total = be.sum(weights, axis=1)[:, None]
        self._weights = weights / be.where(total > 0, total, be.ones_like(total))
        basis: list[BEArray] = []
        for term in (be.ones_like(tilts[0]), *tilts):
            term = self._root * self._split(self._clean(term))
            for vector in basis:
                term = term - be.sum(term * vector, axis=-1)[:, None] * vector
            square = be.sum(term**2, axis=-1)[:, None]
            exists = square > MIN_TILT**2
            unit = term / be.sqrt(be.where(exists, square, be.ones_like(square)))
            basis.append(be.where(exists, unit, be.zeros_like(unit)))
        self._basis = basis

    def _split(self, values: BEArray) -> BEArray:
        """Give each group its own axis."""
        return be.reshape(values, (*values.shape[:-1], *self._shape))

    def _clean(self, values: BEArray) -> BEArray:
        return be.where(self._valid, values, be.zeros_like(values))

    def mean(self, values: BEArray) -> BEArray:
        """Return the weighted mean of each group, repeated for each ray."""
        mean = be.sum(self._weights * self._split(self._clean(values)), axis=1)
        return be.ravel(mean[:, None] * be.ones_like(self._weights))

    def apply(self, values: BEArray) -> BEArray:
        """Return rows without piston and tilt, times the root of the weights.

        Args:
            values: Rows of shape ``(rows, rays)``.
        """
        rows = self._root * self._split(self._clean(values))
        for vector in self._basis:
            rows = rows - be.sum(rows * vector, axis=-1)[..., None] * vector
        return be.reshape(rows, values.shape)

    def sizes(self, values: BEArray) -> np.ndarray:
        """Return the length of each row before piston and tilt are removed."""
        rows = self._root * self._split(self._clean(values))
        return np.sqrt(np.sum(to_numpy(rows) ** 2, axis=(1, 2)))


def orthonormal(vectors: BEArray, sizes: np.ndarray) -> list[BEArray]:
    """Return an orthonormal basis of the rows of ``vectors``.

    Rows that are almost combinations of the others are left out.

    Args:
        vectors: The compensator effects, without piston and tilt.
        sizes: Their sizes before piston and tilt were removed.
    """
    basis: list[BEArray] = []
    for vector, size in zip(vectors, sizes, strict=True):
        for unit in basis:
            vector = vector - be.sum(vector * unit) * unit
        length = be.sqrt(be.sum(vector**2))
        if float(to_numpy(length)) > _RANK_TOL * size:
            basis.append(vector / length)
    return basis
