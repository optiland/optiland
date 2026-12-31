"""Shared thermal refractive-index physics and catalog air evaluation."""

from __future__ import annotations

from typing import Any

import optiland.backend as be
from optiland.environment import EnvironmentalConditions, kohlrausch_refractive_index
from optiland.environment.models.kohlrausch import P_STD_PA
from optiland.materials.definition import (
    ConstantThermal,
    CorningThermal,
    SchottThermal,
    ThermalDefinition,
)


def validate_conditions(temperature_c: Any, pressure_atm: Any = 1.0) -> tuple[Any, Any]:
    """Validate finite temperature (°C) and finite nonnegative pressure (atm)."""
    if pressure_atm is None:
        pressure_atm = 1.0
    if not be.all(be.isfinite(temperature_c)):
        raise ValueError("Temperature must be finite")
    if not be.all(be.isfinite(pressure_atm)) or be.any(pressure_atm < 0):
        raise ValueError("Pressure must be finite and nonnegative")
    return temperature_c, pressure_atm


def air_index(wavelength_um: Any, temperature_c: Any, pressure_atm: Any = 1.0) -> Any:
    """Evaluate catalog air refractive index via the shared Kohlrausch model."""
    temp_c, press_atm = validate_conditions(temperature_c, pressure_atm)
    return kohlrausch_refractive_index(
        wavelength_um,
        EnvironmentalConditions(
            temperature=temp_c,
            pressure=press_atm * P_STD_PA,
        ),
    )


def relative_wavelength(
    wavelength_um: Any,
    reference_temperature_c: float,
    temperature_c: Any,
    pressure_atm: Any = 1.0,
) -> tuple[Any, Any, Any]:
    """Scale ambient wavelength to reference air and return air indices.

    Returns:
        ``(wavelength_relative, n_air_reference, n_air_system)``
    """
    n_air_ref = air_index(wavelength_um, reference_temperature_c, 1.0)
    n_air_sys = air_index(wavelength_um, temperature_c, pressure_atm)
    return wavelength_um * n_air_sys / n_air_ref, n_air_ref, n_air_sys


def schott_dn_abs(
    n_abs_reference: Any,
    wavelength_um: Any,
    coefficients: Any,
    delta_t: Any,
) -> Any:
    """Compute absolute index change using the Schott dn/dT dispersion formula."""
    c = be.asarray(coefficients)
    term1 = c[0] + c[1] * delta_t + c[2] * delta_t**2
    term2 = (c[3] + c[4] * delta_t) / (wavelength_um**2 - c[5] ** 2)
    return (
        (n_abs_reference**2 - 1.0) / (2.0 * n_abs_reference) * (term1 + term2) * delta_t
    )


def constant_dn_abs(
    dn_dt: float,
    reference_temperature_c: float,
    temperature_c: Any,
) -> Any:
    """Compute absolute index change for a constant dn/dT (index units/K)."""
    return dn_dt * (temperature_c - reference_temperature_c)


def corning_dn_abs(
    wavelength_um: Any,
    coefficients: Any,
    reference_temperature_c: float,
    temperature_c: Any,
) -> Any:
    """Compute absolute index change by integrating the Corning dn/dT polynomial.

    Integrates ``(c0 + c1*T + c2*T**2) + (c3 + c4*T + c5*T**2) / lambda**2``
    with respect to temperature from ``reference_temperature_c`` to
    ``temperature_c``.
    """
    c = be.asarray(coefficients)
    dt = temperature_c - reference_temperature_c
    t_avg = 0.5 * (temperature_c + reference_temperature_c)
    t_quad = (
        temperature_c**2
        + temperature_c * reference_temperature_c
        + reference_temperature_c**2
    ) / 3.0
    inv_w2 = 1.0 / (wavelength_um**2)
    return dt * (
        (c[0] + c[1] * t_avg + c[2] * t_quad)
        + inv_w2 * (c[3] + c[4] * t_avg + c[5] * t_quad)
    )


def apply_thermal_correction(
    base_relative_n: Any,
    wavelength_um: Any,
    thermal: ThermalDefinition,
    temperature_c: Any,
    pressure_atm: Any = 1.0,
) -> Any:
    """Apply a native Schott, constant, or Corning thermal record."""
    temp_c, press_atm = validate_conditions(temperature_c, pressure_atm)
    t0 = thermal.reference_temperature_c
    n_air_ref = air_index(wavelength_um, t0, 1.0)
    n_air_sys = air_index(wavelength_um, temp_c, press_atm)
    n_abs_ref = base_relative_n * n_air_ref
    if isinstance(thermal, SchottThermal):
        dn_abs = schott_dn_abs(
            n_abs_ref, wavelength_um, thermal.coefficients, temp_c - t0
        )
    elif isinstance(thermal, ConstantThermal):
        dn_abs = constant_dn_abs(thermal.dn_dt, t0, temp_c)
    elif isinstance(thermal, CorningThermal):
        dn_abs = corning_dn_abs(wavelength_um, thermal.coefficients, t0, temp_c)
    else:
        raise TypeError(f"Unsupported thermal record: {type(thermal).__name__}")
    result = (n_abs_ref + dn_abs) / n_air_sys
    if not be.all(be.isfinite(result)):
        raise ValueError("Thermal correction produced a non-finite refractive index")
    return result
