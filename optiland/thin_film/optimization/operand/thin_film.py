"""Thin Film Operand Module

This module contains the ThinFilmOperand class with static methods for computing
reflectance, transmittance, and absorptance values for thin film stacks.
These operands are designed to work with the optimization framework.

Corentin Nannini, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.thin_film import ThinFilmStack


def _mean_property(
    evaluate: Callable[..., Any],
    wavelength_nm: float | list[float],
    aoi_deg: float,
    polarization: str,
) -> float:
    """Evaluate a stack property and return its scalar value or mean.

    Args:
        evaluate: Bound stack method ``(wavelengths, aoi, polarization)`` such as
            ``stack.reflectance_nm_deg``.
        wavelength_nm: Wavelength(s) in nanometers.
        aoi_deg: Angle of incidence in degrees.
        polarization: Polarization state ('s', 'p', 'u').

    Returns:
        float: The value for a single point, otherwise the mean over all points.
    """
    # Convert to arrays for consistency
    wl_nm = be.atleast_1d(wavelength_nm)
    aoi = be.atleast_1d(aoi_deg)

    values = evaluate(wl_nm, aoi, polarization)

    # Return scalar if single point, mean if multiple points
    if values.size == 1:
        return float(values.item())
    else:
        return float(be.mean(values))


def _weighted_property(
    evaluate: Callable[..., Any],
    wavelengths_nm: list[float],
    weights: list[float],
    aoi_deg: float,
    polarization: str,
) -> float:
    """Evaluate a stack property and return its weighted average.

    Args:
        evaluate: Bound stack method ``(wavelengths, aoi, polarization)`` such as
            ``stack.reflectance_nm_deg``.
        wavelengths_nm: List of wavelengths in nanometers.
        weights: List of weights for each wavelength (normalized internally).
        aoi_deg: Angle of incidence in degrees.
        polarization: Polarization state ('s', 'p', 'u').

    Returns:
        float: The weighted average of the property.
    """
    wl_nm = be.array(wavelengths_nm)
    w = be.array(weights)
    aoi = be.atleast_1d(aoi_deg)

    # Normalize weights
    w = w / be.sum(w)

    values = evaluate(wl_nm, aoi, polarization)

    # Return weighted average
    return float(be.sum(values.flatten() * w))


class ThinFilmOperand:
    """Operand functions for thin film stack optimization.

    This class provides static methods that compute optical properties
    (reflectance, transmittance, absorptance) of thin film stacks.
    These methods are designed to be used as operand functions in the
    optimization framework.
    """

    @staticmethod
    def reflectance(
        stack: ThinFilmStack,
        wavelength_nm: float | list[float],
        aoi_deg: float = 0.0,
        polarization: str = "u",
    ) -> float:
        """Compute reflectance for optimization.

        Args:
            stack: The thin film stack to analyze.
            wavelength_nm: Wavelength(s) in nanometers.
            aoi_deg: Angle of incidence in degrees. Defaults to 0.0.
            polarization: Polarization state ('s', 'p', 'u'). Defaults to 'u'.

        Returns:
            float: The reflectance value. If multiple wavelengths are provided,
                returns the mean reflectance.
        """
        return _mean_property(
            stack.reflectance_nm_deg, wavelength_nm, aoi_deg, polarization
        )

    @staticmethod
    def transmittance(
        stack: ThinFilmStack,
        wavelength_nm: float | list[float],
        aoi_deg: float = 0.0,
        polarization: str = "u",
    ) -> float:
        """Compute transmittance for optimization.

        Args:
            stack: The thin film stack to analyze.
            wavelength_nm: Wavelength(s) in nanometers.
            aoi_deg: Angle of incidence in degrees. Defaults to 0.0.
            polarization: Polarization state ('s', 'p', 'u'). Defaults to 'u'.

        Returns:
            float: The transmittance value. If multiple wavelengths are provided,
                returns the mean transmittance.
        """
        return _mean_property(
            stack.transmittance_nm_deg, wavelength_nm, aoi_deg, polarization
        )

    @staticmethod
    def absorptance(
        stack: ThinFilmStack,
        wavelength_nm: float | list[float],
        aoi_deg: float = 0.0,
        polarization: str = "u",
    ) -> float:
        """Compute absorptance for optimization.

        Args:
            stack: The thin film stack to analyze.
            wavelength_nm: Wavelength(s) in nanometers.
            aoi_deg: Angle of incidence in degrees. Defaults to 0.0.
            polarization: Polarization state ('s', 'p', 'u'). Defaults to 'u'.

        Returns:
            float: The absorptance value. If multiple wavelengths are provided,
                returns the mean absorptance.
        """
        return _mean_property(
            stack.absorptance_nm_deg, wavelength_nm, aoi_deg, polarization
        )

    @staticmethod
    def reflectance_weighted(
        stack: ThinFilmStack,
        wavelengths_nm: list[float],
        weights: list[float],
        aoi_deg: float = 0.0,
        polarization: str = "u",
    ) -> float:
        """Compute weighted reflectance over multiple wavelengths.

        Args:
            stack: The thin film stack to analyze.
            wavelengths_nm: List of wavelengths in nanometers.
            weights: List of weights for each wavelength.
            aoi_deg: Angle of incidence in degrees. Defaults to 0.0.
            polarization: Polarization state ('s', 'p', 'u'). Defaults to 'u'.

        Returns:
            float: The weighted reflectance value.
        """
        return _weighted_property(
            stack.reflectance_nm_deg, wavelengths_nm, weights, aoi_deg, polarization
        )

    @staticmethod
    def transmittance_weighted(
        stack: ThinFilmStack,
        wavelengths_nm: list[float],
        weights: list[float],
        aoi_deg: float = 0.0,
        polarization: str = "u",
    ) -> float:
        """Compute weighted transmittance over multiple wavelengths.

        Args:
            stack: The thin film stack to analyze.
            wavelengths_nm: List of wavelengths in nanometers.
            weights: List of weights for each wavelength.
            aoi_deg: Angle of incidence in degrees. Defaults to 0.0.
            polarization: Polarization state ('s', 'p', 'u'). Defaults to 'u'.

        Returns:
            float: The weighted transmittance value.
        """
        return _weighted_property(
            stack.transmittance_nm_deg, wavelengths_nm, weights, aoi_deg, polarization
        )

    @staticmethod
    def absorptance_weighted(
        stack: ThinFilmStack,
        wavelengths_nm: list[float],
        weights: list[float],
        aoi_deg: float = 0.0,
        polarization: str = "u",
    ) -> float:
        """Compute weighted absorptance over multiple wavelengths.

        Args:
            stack: The thin film stack to analyze.
            wavelengths_nm: List of wavelengths in nanometers.
            weights: List of weights for each wavelength.
            aoi_deg: Angle of incidence in degrees. Defaults to 0.0.
            polarization: Polarization state ('s', 'p', 'u'). Defaults to 'u'.

        Returns:
            float: The weighted absorptance value.
        """
        return _weighted_property(
            stack.absorptance_nm_deg, wavelengths_nm, weights, aoi_deg, polarization
        )
