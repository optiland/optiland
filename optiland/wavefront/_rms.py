"""RMS of a sampled wavefront.

The one definition of the RMS wavefront error, shared by the wavefront classes,
the analyses and the optimization operands.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import optiland.backend as be

from .wavefront import Wavefront

if TYPE_CHECKING:
    from optiland._types import BEArray
    from optiland.distribution import BaseDistribution
    from optiland.wavefront.wavefront_data import WavefrontData


def weighted_rms(
    data: WavefrontData, distribution: BaseDistribution, remove_tilt: bool = False
) -> BEArray:
    """Return the RMS of the OPD about its weighted mean, in waves.

    The weight of a ray is its intensity times its quadrature weight, if the
    distribution has quadrature weights. Rays without intensity do not count.

    Args:
        data: The wavefront of one field and wavelength.
        distribution: The pupil distribution that ``data`` was sampled with.
        remove_tilt: If True, also remove x/y tilt with a weighted
            least-squares plane fit over the exit pupil coordinates.

    Returns:
        The RMS wavefront error in waves. NaN if no ray has intensity.
    """
    weights = data.intensity
    quad_weights = getattr(distribution, "weights", None)
    if quad_weights is not None and len(quad_weights) == len(weights):
        weights = weights * quad_weights

    # A lost ray can hold NaN, and 0 * NaN is NaN. So a zero weight alone does
    # not remove the ray from the sums or from the gradient.
    valid = data.intensity > 0
    zero = be.zeros_like(data.opd)
    weights = be.where(valid, weights, zero)
    weights = weights / be.sum(weights)
    opd = be.where(valid, data.opd, zero)

    if remove_tilt:
        weighted = replace(
            data,
            pupil_x=be.where(valid, data.pupil_x, zero),
            pupil_y=be.where(valid, data.pupil_y, zero),
            opd=opd,
            intensity=weights,
        )
        residual = Wavefront.fit_and_remove_tilt(weighted, remove_piston=True)
    else:
        residual = opd - be.sum(weights * opd)
    return be.sqrt(be.sum(weights * residual**2))
