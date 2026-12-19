"""Shared per-bin variance estimators for detector results.

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np


def variance_of_sum(flux: np.ndarray, flux_sq: np.ndarray, num_rays: int) -> np.ndarray:
    """Variance of a per-bin flux sum under the fixed-N estimator.

    Each of ``N`` launched rays contributes an iid random amount ``c`` to a
    bin (zero if it never lands there), so the bin holds ``S = sum(c)``. Then
    ``Var(S) = N * Var(c) ~= sum(c**2) - S**2 / N``, which is what this
    returns, clipped at zero. With several sources ``N`` is the total ray
    count, which overestimates the variance (conservative).

    Args:
        flux: Per-bin flux ``S`` [W].
        flux_sq: Per-bin sum of squared ray contributions [W^2].
        num_rays: Rays launched in the trace. When 0 (unknown) the estimate
            falls back to ``flux_sq``.

    Returns:
        Per-bin variance [W^2], same shape as ``flux``.
    """
    flux = np.asarray(flux, dtype=np.float64)
    flux_sq = np.asarray(flux_sq, dtype=np.float64)
    if num_rays <= 0:
        return flux_sq.copy()
    return np.maximum(flux_sq - flux**2 / float(num_rays), 0.0)


def relative_error_of_sum(flux: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Relative standard error ``sqrt(variance) / flux`` per bin.

    Args:
        flux: Per-bin flux [W].
        variance: Per-bin variance [W^2].

    Returns:
        Relative error, NaN on unlit bins (``flux <= 0``).
    """
    flux = np.asarray(flux, dtype=np.float64)
    out = np.full(flux.shape, np.nan, dtype=np.float64)
    lit = flux > 0.0
    out[lit] = np.sqrt(variance[lit]) / flux[lit]
    return out
