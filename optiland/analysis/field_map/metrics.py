"""Evaluate optical metrics at a single field point and wavelength."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import optiland.backend as be
from optiland.analysis.spot_diagram import SpotDiagram
from optiland.distribution import create_distribution
from optiland.wavefront import OPD, ZernikeOPD

if TYPE_CHECKING:
    from optiland._types import DistributionType
    from optiland.optic import Optic


@dataclass(frozen=True)
class MetricValue:
    """Value of a field metric, optionally with an orientation in radians.

    Args:
        magnitude: Metric value in its declared unit, or NaN if unavailable.
        angle: Orientation from +Hx toward +Hy, or None for a scalar or an
            undefined orientation.
    """

    magnitude: float
    angle: float | None = None


class FieldMapMetric(ABC):
    """Strategy for evaluating one point of a field map.

    Implementations declare a plot title, unit, and whether they return an angle.
    """

    name: str
    unit: str
    is_vector: bool

    @abstractmethod
    def evaluate(
        self, optic: Optic, Hx: float, Hy: float, wavelength: float
    ) -> MetricValue:
        """Evaluate the metric at a normalized field and wavelength in µm.

        Return a NaN magnitude if there are insufficient usable samples.
        """


class _QuietSpotDiagram(SpotDiagram):
    """SpotDiagram without the lost-ray warning.

    A field map shows a failed point as NaN, so one warning per cell is noise.
    """

    def _warn_lost_rays(self) -> None:
        """Emits nothing."""


class RmsSpotMetric(FieldMapMetric):
    """RMS geometric spot radius about the monochromatic centroid, in µm.

    Args:
        num_rays: Pupil sampling parameter (number of rings for hexapolar).
        distribution: Pupil sampling pattern accepted by SpotDiagram.
    """

    name = "RMS spot radius"
    unit = "µm"
    is_vector = False

    def __init__(
        self, num_rays: int = 6, distribution: DistributionType = "hexapolar"
    ) -> None:
        if num_rays < 1:
            raise ValueError("num_rays must be at least 1.")
        create_distribution(distribution)
        self.num_rays = num_rays
        self.distribution = distribution

    def evaluate(
        self, optic: Optic, Hx: float, Hy: float, wavelength: float
    ) -> MetricValue:
        """Use the existing spot analysis for this field and wavelength."""
        spot = _QuietSpotDiagram(
            optic,
            fields=[(Hx, Hy)],
            wavelengths=[wavelength],
            num_rings=self.num_rays,
            distribution=self.distribution,
            reference="centroid",
        )
        if spot.lost_rays[0][0] or be.size(spot.data[0][0].x) == 0:
            return MetricValue(float("nan"))
        return MetricValue(spot.rms_spot_radius()[0][0].item() * 1e3)


class RmsWavefrontMetric(FieldMapMetric):
    """RMS OPD about its mean, in waves, on the chief-ray reference sphere.

    Args:
        num_rings: Number of hexapolar pupil rings to trace.
    """

    name = "RMS wavefront error"
    unit = "waves"
    is_vector = False

    def __init__(self, num_rings: int = 6) -> None:
        if num_rings < 1:
            raise ValueError("num_rings must be at least 1.")
        self.num_rings = num_rings

    def evaluate(
        self, optic: Optic, Hx: float, Hy: float, wavelength: float
    ) -> MetricValue:
        """Use the existing OPD RMS over the surviving pupil rays."""
        wavefront = OPD(optic, (Hx, Hy), wavelength, num_rays=self.num_rings)
        return MetricValue(wavefront.rms().item())


class ZernikeVectorMetric(FieldMapMetric):
    """Orientation and coefficient amplitude of a Fringe Zernike pair.

    The amplitude is the Euclidean norm of the two coefficients in waves.
    Astigmatism uses Z5/Z6 and half the coefficient angle; coma uses Z7/Z8
    and the full coefficient angle.

    Args:
        pair: Aberration to extract from the OPD fit.
        num_terms: Number of Fringe terms, including both terms of the pair.
    """

    unit = "waves"
    is_vector = True

    def __init__(
        self, pair: Literal["astigmatism", "coma"], num_terms: int = 37
    ) -> None:
        if pair not in ("astigmatism", "coma"):
            raise ValueError("pair must be 'astigmatism' or 'coma'.")
        self._start, self._azimuthal_order = (4, 2) if pair == "astigmatism" else (6, 1)
        if num_terms < self._start + 2:
            raise ValueError(f"num_terms must include both Fringe terms for {pair}.")
        self.name = f"Zernike {pair}"
        self.num_terms = num_terms

    def evaluate(
        self, optic: Optic, Hx: float, Hy: float, wavelength: float
    ) -> MetricValue:
        """Fit the OPD and convert the selected coefficients to polar form."""
        fit = ZernikeOPD(
            optic, (Hx, Hy), wavelength, zernike_type="fringe", num_terms=self.num_terms
        )
        if fit.num_pts < self.num_terms:
            return MetricValue(float("nan"))
        a, b = fit.coeffs[self._start : self._start + 2]
        amplitude = be.hypot(a, b).item()
        angle = be.arctan2(b, a).item() / self._azimuthal_order if amplitude else None
        return MetricValue(amplitude, angle)
