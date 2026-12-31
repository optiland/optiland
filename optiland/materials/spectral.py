"""Shared validation and interpolation of spectral material data."""

from __future__ import annotations

import math
from typing import Any, Literal

import optiland.backend as be

BoundsPolicy = Literal["raise", "clamp"]


def validate_bounds(bounds: BoundsPolicy) -> BoundsPolicy:
    """Validate the policy used outside a tabulated spectral interval."""
    if not isinstance(bounds, str) or bounds not in ("raise", "clamp"):
        raise ValueError(f"Unknown spectral bounds policy: {bounds!r}")
    return bounds


def finite_scalar(value: Any, label: str) -> float:
    """Copy a single finite scalar to an owned Python float."""
    if isinstance(value, bool) or getattr(value, "requires_grad", False):
        raise ValueError(f"{label} must be a finite scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be a finite scalar") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def finite_values(values: Any, label: str) -> tuple[float, ...]:
    """Copy a finite numerical sequence to owned, backend-independent values."""
    try:
        source = tuple(values)
        if any(getattr(value, "requires_grad", False) for value in source):
            raise ValueError("Owned optical data cannot contain trainable parameters")
        result = tuple(float(value) for value in source)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be a finite numerical sequence") from error
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{label} must be finite")
    return result


def wavelength_limits(values: Any) -> tuple[float, float] | None:
    """Validate optional, positive and increasing wavelength limits."""
    if values is None:
        return None
    limits = finite_values(values, "Wavelength limits")
    if len(limits) != 2 or not 0 < limits[0] < limits[1]:
        raise ValueError("Wavelength limits must be positive and increasing")
    return limits[0], limits[1]


def paired_samples(
    wavelengths: Any, values: Any, *, nonnegative: bool = False
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate and sort at least two paired samples without changing their values."""
    waves = finite_values(wavelengths, "Sample wavelengths")
    samples = finite_values(values, "Sample values")
    if len(waves) < 2 or len(waves) != len(samples):
        raise ValueError("Spectral data requires at least two paired samples")
    if any(wave <= 0 for wave in waves) or len(set(waves)) != len(waves):
        raise ValueError("Sample wavelengths must be positive and distinct")
    if nonnegative and any(value < 0 for value in samples):
        raise ValueError("Extinction samples must be nonnegative")
    pairs = sorted(zip(waves, samples, strict=True))
    return tuple(w for w, _ in pairs), tuple(v for _, v in pairs)


def checked_wavelengths(wavelength: Any, limits: Any = None) -> Any:
    """Check finite positive wavelengths and preserve the query shape."""
    wave = be.atleast_1d(be.asarray(wavelength))
    if not be.all(be.isfinite(wave)) or be.any(wave <= 0):
        raise ValueError("Wavelengths must be finite and positive")
    if limits is not None and (be.any(wave < limits[0]) or be.any(wave > limits[1])):
        raise ValueError("Wavelength outside material range")
    return wave


def interpolate_linear(
    wavelength: Any,
    sample_wavelengths: Any,
    values: Any,
    *,
    bounds: BoundsPolicy = "raise",
) -> Any:
    """Interpolate spectral samples with an explicit adapter-selected bounds policy.

    Strict evaluation rejects extrapolation; clamping holds endpoint values.
    Sorting/physical validation belongs to the adapter. Distinct
    samples must remain ordered at the active numerical precision.
    """
    wave = be.asarray(wavelength)
    samples = be.asarray(sample_wavelengths)
    data = be.asarray(values)
    validate_bounds(bounds)
    if len(samples) == 0 or len(samples) != len(data):
        raise ValueError("Spectral interpolation requires paired samples")
    if be.any(samples[1:] <= samples[:-1]):
        raise ValueError(
            "Sample wavelengths must remain distinct and increasing at the "
            "active backend precision"
        )
    if bounds == "raise" and (
        not be.all(be.isfinite(wave))
        or be.any(wave < samples[0])
        or be.any(wave > samples[-1])
    ):
        raise ValueError("Wavelength outside tabulated range")
    if len(samples) == 1:
        return data[0] + wave * 0
    return be.interp(wave, samples, data)


def interpolate_quadratic(
    wavelength: Any,
    sample_wavelengths: Any,
    values: Any,
) -> Any:
    """Interpolate strictly within support using the three nearest samples.

    Equal-distance ties break toward shorter wavelengths. Two-sample tables
    fall back to linear interpolation.
    """
    wave = be.atleast_1d(be.asarray(wavelength))
    samples = be.asarray(sample_wavelengths)
    data = be.asarray(values)
    if len(samples) < 2 or len(samples) != len(data):
        raise ValueError("Quadratic interpolation requires at least two paired samples")
    if be.any(samples[1:] <= samples[:-1]):
        raise ValueError(
            "Sample wavelengths must remain distinct and increasing at the "
            "active backend precision"
        )
    if (
        not be.all(be.isfinite(wave))
        or be.any(wave < samples[0])
        or be.any(wave > samples[-1])
    ):
        raise ValueError("Wavelength outside tabulated range")
    if len(samples) == 2:
        return be.interp(wave, samples, data)
    wave_flat = be.reshape(wave, (-1,))
    left = be.abs(wave_flat[:, None] - samples[:-2][None, :])
    right = be.abs(wave_flat[:, None] - samples[2:][None, :])
    idx = be.argmin(be.maximum(left, right), axis=1)
    x0 = samples[idx]
    x1 = samples[idx + 1]
    x2 = samples[idx + 2]
    y0 = data[idx]
    y1 = data[idx + 1]
    y2 = data[idx + 2]
    l0 = (wave_flat - x1) * (wave_flat - x2) / ((x0 - x1) * (x0 - x2))
    l1 = (wave_flat - x0) * (wave_flat - x2) / ((x1 - x0) * (x1 - x2))
    l2 = (wave_flat - x0) * (wave_flat - x1) / ((x2 - x0) * (x2 - x1))
    result = y0 * l0 + y1 * l1 + y2 * l2
    if not be.all(be.isfinite(result)):
        raise ValueError("Quadratic interpolation produced a non-finite value")
    return be.reshape(result, wave.shape)


def evaluate_transmission(
    wavelength: Any,
    sample_wavelengths: Any,
    values: Any,
) -> Any:
    """Interpolate internal transmission and reject unphysical values."""
    transmission = interpolate_quadratic(wavelength, sample_wavelengths, values)
    if be.any(transmission < 0.0) or be.any(transmission > 1.0):
        raise ValueError(
            "Interpolated internal transmission is outside the physical [0, 1] range"
        )
    return transmission


def transmission_to_k(
    wavelength: Any,
    transmission: Any,
    thickness_mm: float,
) -> Any:
    """Convert internal transmission at ``thickness_mm`` to extinction k."""
    wave = be.atleast_1d(be.asarray(wavelength))
    t_val = be.asarray(transmission)
    if be.any(t_val <= 0.0):
        raise ValueError(
            "Zero internal transmission cannot be represented by a finite "
            "extinction coefficient"
        )
    denom = 4.0 * be.pi * 1000.0 * thickness_mm
    return -(wave * be.log(t_val)) / denom + 0.0


def scale_transmission(
    transmission: Any,
    reference_thickness_mm: float,
    thickness_mm: float,
) -> Any:
    """Scale internal transmission from reference thickness to target thickness."""
    target = finite_scalar(thickness_mm, "Thickness")
    if target < 0.0:
        raise ValueError("Thickness must be nonnegative")
    t_val = be.asarray(transmission)
    if target == 0.0:
        return be.ones_like(t_val)
    if target == reference_thickness_mm:
        return t_val
    ratio = target / reference_thickness_mm
    safe_t = be.where(t_val > 0.0, t_val, be.ones_like(t_val))
    return be.where(t_val == 0.0, be.zeros_like(t_val), safe_t**ratio)
