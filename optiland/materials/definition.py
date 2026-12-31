"""Private immutable optical records and the native material-definition codec."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from optiland.environment.models.kohlrausch import ALPHA_T, T_REF_C
from optiland.materials.dispersion import validate_formula
from optiland.materials.spectral import (
    finite_scalar,
    finite_values,
    paired_samples,
    wavelength_limits,
)


@dataclass(frozen=True, slots=True)
class IndexTable:
    """Owned refractive-index samples at wavelengths in micrometers."""

    wavelengths_um: tuple[float, ...]
    indices: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class FormulaDispersion:
    """Analytic refractiveindex.info coefficients and optional validity limits."""

    formula: str
    coefficients: tuple[float, ...]
    wavelength_range_um: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class ExtinctionTable:
    """Owned extinction-coefficient samples, on an independent wavelength grid."""

    wavelengths_um: tuple[float, ...]
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class TransmissionTable:
    """Owned internal-transmission samples at a declared thickness in millimeters."""

    wavelengths_um: tuple[float, ...]
    values: tuple[float, ...]
    thickness_mm: float


@dataclass(frozen=True, slots=True)
class SchottThermal:
    """Schott dn/dT coefficients (D0, D1, D2, E0, E1, lambda_tk) in index/K and µm."""

    reference_temperature_c: float
    coefficients: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ConstantThermal:
    """Constant absolute dn/dT (index units/K) about a reference temperature (°C)."""

    reference_temperature_c: float
    dn_dt: float


@dataclass(frozen=True, slots=True)
class CorningThermal:
    """Corning absolute dn/dT polynomial coefficients in index/K and µm²/K."""

    reference_temperature_c: float
    coefficients: tuple[float, ...]


ThermalDefinition = SchottThermal | ConstantThermal | CorningThermal


@dataclass(frozen=True, slots=True)
class MaterialDefinition:
    """A complete supported inline optical definition, without provenance or I/O."""

    dispersion: IndexTable | FormulaDispersion
    extinction: ExtinctionTable | TransmissionTable | None = None
    thermal: ThermalDefinition | None = None


def _fields(
    data: Any, required: set[str], optional: set[str] | frozenset[str] = frozenset()
) -> None:
    if not isinstance(data, dict):
        raise ValueError("Material definition components must be objects")
    missing = required - data.keys()
    unknown = data.keys() - required - optional
    if missing or unknown:
        raise ValueError(
            f"Invalid material definition fields: missing {sorted(missing)}, "
            f"unknown {sorted(unknown)}"
        )


def _reference_temperature(value: Any) -> float:
    temp_c = finite_scalar(value, "Reference temperature")
    if 1.0 + (temp_c - T_REF_C) * ALPHA_T <= 0.0:
        raise ValueError(
            f"Reference temperature {temp_c}°C results in non-positive air scaling "
            "denominator"
        )
    return temp_c


def _parse_dispersion(dispersion: Any) -> IndexTable | FormulaDispersion:
    if not isinstance(dispersion, dict):
        raise ValueError("Material dispersion must be an object")
    kind = dispersion.get("kind")
    if kind == "tabulated":
        _fields(dispersion, {"kind", "wavelengths_um", "indices"})
        waves, values = paired_samples(
            dispersion["wavelengths_um"], dispersion["indices"]
        )
        return IndexTable(waves, values)
    if kind == "formula":
        _fields(
            dispersion, {"kind", "formula", "coefficients"}, {"wavelength_range_um"}
        )
        formula = dispersion["formula"]
        coefficients = finite_values(
            dispersion["coefficients"], "Dispersion coefficients"
        )
        validate_formula(formula, coefficients)
        return FormulaDispersion(
            formula,
            coefficients,
            wavelength_limits(dispersion.get("wavelength_range_um")),
        )
    raise ValueError(f"Unsupported dispersion kind: {kind!r}")


def _parse_extinction(
    extinction: Any,
) -> ExtinctionTable | TransmissionTable | None:
    if extinction is None:
        return None
    if not isinstance(extinction, dict):
        raise ValueError("Material extinction must be an object")
    kind = extinction.get("kind")
    if kind == "tabulated_k":
        _fields(extinction, {"kind", "wavelengths_um", "values"})
        waves, values = paired_samples(
            extinction["wavelengths_um"], extinction["values"], nonnegative=True
        )
        return ExtinctionTable(waves, values)
    if kind == "internal_transmission":
        _fields(extinction, {"kind", "wavelengths_um", "values", "thickness_mm"})
        waves, values = paired_samples(
            extinction["wavelengths_um"], extinction["values"], nonnegative=True
        )
        if any(value > 1.0 for value in values):
            raise ValueError("Internal transmission samples must be within [0, 1]")
        thickness_mm = finite_scalar(
            extinction["thickness_mm"], "Transmission thickness_mm"
        )
        if thickness_mm <= 0.0:
            raise ValueError("Transmission thickness_mm must be positive")
        return TransmissionTable(waves, values, thickness_mm)
    raise ValueError(f"Unsupported extinction kind: {kind!r}")


def _parse_thermal(thermal: Any) -> ThermalDefinition | None:
    if thermal is None:
        return None
    if not isinstance(thermal, dict):
        raise ValueError("Thermal definition must be an object")
    kind = thermal.get("kind")
    if kind == "schott":
        _fields(thermal, {"kind", "reference_temperature_c", "coefficients"})
        t0 = _reference_temperature(thermal["reference_temperature_c"])
        coeffs = finite_values(thermal["coefficients"], "Schott thermal coefficients")
        if len(coeffs) != 6:
            raise ValueError("Schott thermal definition requires 6 coefficients")
        return SchottThermal(t0, coeffs)
    if kind == "constant":
        _fields(thermal, {"kind", "reference_temperature_c", "dn_dt"})
        t0 = _reference_temperature(thermal["reference_temperature_c"])
        dn_dt = finite_scalar(thermal["dn_dt"], "Constant dn_dt")
        return ConstantThermal(t0, dn_dt)
    if kind == "corning":
        _fields(thermal, {"kind", "reference_temperature_c", "coefficients"})
        t0 = _reference_temperature(thermal["reference_temperature_c"])
        coeffs = finite_values(thermal["coefficients"], "Corning thermal coefficients")
        if len(coeffs) != 6:
            raise ValueError("Corning thermal definition requires 6 coefficients")
        return CorningThermal(t0, coeffs)
    raise ValueError(f"Thermal definition has unsupported kind: {kind!r}")


def definition_from_dict(data: dict[str, Any]) -> MaterialDefinition:
    """Validate native optical data once and copy it into immutable records."""
    _fields(data, {"dispersion"}, {"extinction", "thermal"})
    return MaterialDefinition(
        _parse_dispersion(data["dispersion"]),
        _parse_extinction(data.get("extinction")),
        _parse_thermal(data.get("thermal")),
    )


def _encode_extinction(
    table: ExtinctionTable | TransmissionTable | None,
) -> dict[str, Any] | None:
    if table is None:
        return None
    if isinstance(table, ExtinctionTable):
        return {
            "kind": "tabulated_k",
            "wavelengths_um": list(table.wavelengths_um),
            "values": list(table.values),
        }
    return {
        "kind": "internal_transmission",
        "wavelengths_um": list(table.wavelengths_um),
        "values": list(table.values),
        "thickness_mm": table.thickness_mm,
    }


def _encode_thermal(thermal: ThermalDefinition | None) -> dict[str, Any] | None:
    if thermal is None:
        return None
    if isinstance(thermal, SchottThermal):
        return {
            "kind": "schott",
            "reference_temperature_c": thermal.reference_temperature_c,
            "coefficients": list(thermal.coefficients),
        }
    if isinstance(thermal, ConstantThermal):
        return {
            "kind": "constant",
            "reference_temperature_c": thermal.reference_temperature_c,
            "dn_dt": thermal.dn_dt,
        }
    return {
        "kind": "corning",
        "reference_temperature_c": thermal.reference_temperature_c,
        "coefficients": list(thermal.coefficients),
    }


def definition_to_dict(definition: MaterialDefinition) -> dict[str, Any]:
    """Encode independent native containers without caches or backend state."""
    index = definition.dispersion
    if isinstance(index, IndexTable):
        dispersion = {
            "kind": "tabulated",
            "wavelengths_um": list(index.wavelengths_um),
            "indices": list(index.indices),
        }
    else:
        dispersion = {
            "kind": "formula",
            "formula": index.formula,
            "coefficients": list(index.coefficients),
            "wavelength_range_um": (
                list(index.wavelength_range_um) if index.wavelength_range_um else None
            ),
        }
    return {
        "dispersion": dispersion,
        "extinction": _encode_extinction(definition.extinction),
        "thermal": _encode_thermal(definition.thermal),
    }
