"""Polynomial pupil maps of ray aiming.

A pupil map gives the launch of a ray from the point that it must hit on the
stop, for one field at one wavelength. It is a polynomial of total degree 5 in
the stop coordinates, fitted to a few exact rays. It is a starting value, never a
result: each ray that starts from it is traced and corrected.

The maps of many groups are one structured array with an entry per group
(:data:`PUPIL_MAP`), so they are evaluated and stored together. They hold plain
numbers and never a graph.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from optiland.rays.ray_aiming.pupil_map import PupilMapCache

if TYPE_CHECKING:
    from optiland.optic import Optic

_MAX_ORDER = 5


def _num_terms(order: int) -> int:
    """Number of terms of a polynomial in two variables of a total degree."""
    return (order + 1) * (order + 2) // 2


_NUM_TERMS = _num_terms(_MAX_ORDER)
# Fewest calibration rays for a fit of each order. Fewer rays leave a part of the
# stop empty, where a polynomial of higher degree runs away.
_MIN_RAYS = {5: 32, 3: 15}
# Rays per evaluation. The terms of a large bundle would take much memory.
_BLOCK = 8192

#: One pupil map. ``field`` is ``(Hx, Hy, wavelength)``. ``chief`` is the launch
#: state of the chief ray, and ``chief_offset`` its distance from the paraxial
#: chief ray (see ``Calibration``). ``coefficients`` give the launch parameters
#: ``(xi, eta)`` relative to the chief ray, on stop coordinates in units of
#: ``radius``. ``fold_sign`` is the sign of the determinant of the map on the
#: regular side of the pupil. ``state`` identifies the system that it was fitted
#: for, and ``last_use`` orders the maps of a store.
PUPIL_MAP = np.dtype(
    [
        ("field", float, 3),
        ("chief", float, 6),
        ("chief_offset", float, 2),
        ("coefficients", float, (2, _NUM_TERMS)),
        ("radius", float),
        ("fold_sign", float),
        ("order", int),
        ("state", np.int64),
        ("last_use", np.int64),
    ]
)

# Each term is a Chebyshev polynomial of the second kind, U_n, of the coordinate
# along one of n + 1 directions. These terms are orthogonal on the unit disk like
# the Zernike polynomials, and their derivatives have no special case at the
# centre (Logan and Shepp, Duke Math. J. 42, 1975).
_DEGREE = np.repeat(np.arange(_MAX_ORDER + 1), np.arange(1, _MAX_ORDER + 2))
_ANGLE = np.pi * (np.arange(_NUM_TERMS) - _DEGREE * (_DEGREE + 1) // 2) / (_DEGREE + 1)
_DIRECTION = np.stack([np.cos(_ANGLE), np.sin(_ANGLE)])


def pupil_basis(point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate all terms at some points of the unit disk.

    Args:
        point: The points, shape ``(2, n)``.

    Returns:
        tuple: The terms, shape ``(num_terms, n)``, and their derivatives with
        respect to the two coordinates, shape ``(2, num_terms, n)``.
    """
    along = _DIRECTION.T @ point
    value, slope = np.ones_like(along), np.zeros_like(along)
    before, slope_before = np.zeros_like(along), np.zeros_like(along)
    for degree in range(1, _MAX_ORDER + 1):
        # U_n = 2 t U_(n-1) - U_(n-2), for the terms of this degree and above.
        rest = slice(_num_terms(degree - 1), None)
        t, u, du = 2.0 * along[rest], value[rest].copy(), slope[rest].copy()
        value[rest] = t * u - before[rest]
        slope[rest] = 2.0 * u + t * du - slope_before[rest]
        before[rest], slope_before[rest] = u, du
    return value, _DIRECTION[:, :, None] * slope


def linear_coefficients(linear_map: np.ndarray) -> np.ndarray:
    """Coefficients of linear maps.

    Args:
        linear_map: The matrices, shape ``(2, 2, n)``.

    Returns:
        np.ndarray: The coefficients, shape ``(n, 2, num_terms)``.
    """
    coefficients = np.zeros((linear_map.shape[2], 2, _NUM_TERMS))
    coefficients[:, :, 1:3] = np.moveaxis(linear_map, -1, 0) / 2.0  # U_1(t) = 2 t
    return coefficients


def fit_coefficients(
    point: np.ndarray, offset: np.ndarray, linear: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the maps of ``n`` groups to their calibration rays by least squares.

    Args:
        point: Stop points of the calibration rays in units of the stop radius,
            shape ``(2, num_points)``.
        offset: Launch parameters of the rays relative to the chief ray, shape
            ``(n, 2, num_points)``. NaN for a ray to leave out.
        linear: Coefficients of the linear maps, which stay where too few rays are
            left.

    Returns:
        tuple: The coefficients, shape ``(n, 2, num_terms)``, and the order of
        each fit.
    """
    coefficients = linear.copy()
    good = np.isfinite(offset[:, 0])
    order = np.ones(len(offset), dtype=int)
    for fit_order, fewest in sorted(_MIN_RAYS.items()):
        order[good.sum(axis=1) >= fewest] = fit_order
    basis = pupil_basis(point)[0].T
    offset = np.where(good[:, None], offset, 0.0)
    for fit_order in _MIN_RAYS:
        rows = np.flatnonzero(order == fit_order)
        if not len(rows):
            continue
        terms = _num_terms(fit_order)
        # Most groups have all their rays, so few different inverses are needed.
        patterns, pattern = np.unique(good[rows], axis=0, return_inverse=True)
        inverse = np.linalg.pinv(patterns[:, :, None] * basis[:, :terms])
        coefficients[rows, :, :terms] = np.einsum(
            "gcp,gkp->gck", offset[rows], inverse[pattern.reshape(-1)]
        )
    return coefficients, order


def evaluate_maps(
    maps: np.ndarray, group: np.ndarray, point: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Launch parameters of rays from their pupil maps.

    Args:
        maps: The maps, of type :data:`PUPIL_MAP`.
        group: Index of the map of each ray.
        point: Stop point of each ray in mm, shape ``(2, n)``.

    Returns:
        tuple: ``(xi, eta)`` relative to the chief ray, shape ``(2, n)``, and its
        derivative with respect to the stop point, shape ``(2, 2, n)``.
    """
    offset = np.empty((2, len(group)))
    derivative = np.empty((2, 2, len(group)))
    for start in range(0, len(group), _BLOCK):
        rays = slice(start, start + _BLOCK)
        # With one map, one entry broadcasts to all rays.
        index = group[rays] if len(maps) > 1 else np.zeros(1, dtype=int)
        coefficients, radius = maps["coefficients"][index], maps["radius"][index]
        value, slope = pupil_basis(point[:, rays] / radius)
        offset[:, rays] = np.einsum("nck,kn->cn", coefficients, value)
        derivative[..., rays] = np.einsum("nck,akn->can", coefficients, slope) / radius
    return offset, derivative


class PupilMapStore:
    """The latest pupil maps of one optic. The least recently used are dropped.

    A map is fresh as long as nothing has changed that moves a ray up to the stop.
    A map of an earlier state, or of another field, only gives the offset from
    which the chief ray is solved.
    """

    def __init__(self, capacity: int = 1024) -> None:
        """Set up an empty store.

        Args:
            capacity: Largest number of maps to keep.
        """
        self._capacity = capacity
        self._maps = np.zeros(0, dtype=PUPIL_MAP)
        self._tree: cKDTree | None = None
        self._state = 0
        self._clock = 0

    def __len__(self) -> int:
        return len(self._maps)

    @property
    def state(self) -> int:
        """Identifies the present state of the system."""
        return self._state

    def sync(self, optic: Optic) -> None:
        """Start a call: read the present state of the system."""
        self._state = PupilMapCache().fingerprint(optic)
        self._clock += 1

    @staticmethod
    def _key(field: np.ndarray) -> np.ndarray:
        """Search key: the nearest field counts, then the nearest wavelength."""
        return field * (1.0, 1.0, 1e-6)

    def find(self, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Look up the nearest map of each group.

        Args:
            field: ``(Hx, Hy, wavelength)`` of the groups, shape ``(n, 3)``.

        Returns:
            tuple: The maps (NaN offsets if the store is empty), and which of them
            are fresh maps of exactly the requested group.
        """
        if self._tree is None:
            maps = np.zeros(len(field), dtype=PUPIL_MAP)
            maps["chief_offset"] = maps["radius"] = np.nan
            return maps, np.zeros(len(field), dtype=bool)
        # The search rejects NaN. Any map will do for a field that has no solution.
        key = np.nan_to_num(self._key(field), posinf=0.0, neginf=0.0)
        _, index = self._tree.query(key)
        maps = self._maps[index]
        same = (maps["field"] == field).all(axis=1)
        self._maps["last_use"][index[same]] = self._clock
        return maps, same & (maps["state"] == self._state)

    def put(self, maps: np.ndarray) -> None:
        """Store new maps in place of the old ones of the same groups."""
        maps = maps.copy()
        maps["state"], maps["last_use"] = self._state, self._clock
        merged = np.concatenate([maps, self._maps])
        _, first = np.unique(merged["field"], axis=0, return_index=True)
        merged = merged[first]
        newest = np.argsort(-merged["last_use"], kind="stable")[: self._capacity]
        self._maps = merged[newest]
        self._tree = cKDTree(self._key(self._maps["field"]))
