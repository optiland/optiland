"""Materials preview worker: trace a glass swap against the current design.

``prepare_material_preview`` has the calculation-job signature of
``prepare_operand_values``. It restores the snapshot on the NumPy backend
(whatever the GUI uses), builds the compensated candidate with
:func:`glass_substitution.substitute`, and compares a headline plus a chromatic
row before and after. It never raises: failures come back as
``PreviewResult.error``.

Units: the RMS spot headline is in lens units (usually mm), axial and lateral
colour in lens units, ``wfe_after`` in waves RMS at the primary wavelength.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be

from .glass_substitution import substitute
from .job_records import BackendConfig, CalculationCancelled, check_cancelled
from .materials_model import Compensation, PreviewRequest, PreviewResult

if TYPE_CHECKING:
    from optiland.optic import Optic

logger = logging.getLogger(__name__)

COARSE_RINGS = 3
FULL_RINGS = 6


def _wavelengths(optic: Optic, coarse: bool) -> list[float]:
    values = [float(w) for w in optic.wavelengths.get_wavelengths()]
    if not coarse:
        return values
    primary = float(optic.primary_wavelength)
    return sorted({min(values), primary, max(values)})


def _fields(optic: Optic, coarse: bool) -> list[tuple[float, float]]:
    coords = [(float(hx), float(hy)) for hx, hy in optic.fields.get_field_coords()]
    if not coarse or len(coords) <= 2:
        return coords
    radius = [math.hypot(*c) for c in coords]
    return [coords[radius.index(min(radius))], coords[radius.index(max(radius))]]


def spot_rms(optic: Optic, fields: list, wavelengths: list[float], rings: int) -> float:
    """Return the polychromatic RMS spot radius averaged over ``fields``.

    All wavelengths of one field are pooled about their common centroid.

    Args:
        optic: The optic, already on the NumPy backend.
        fields: Normalised ``(Hx, Hy)`` coordinates.
        wavelengths: Wavelengths in micrometres.
        rings: Hexapolar ring count.

    Returns:
        The mean over fields of ``sqrt(mean(dx^2 + dy^2))``; NaN if no ray lands.
    """
    values = []
    for hx, hy in fields:
        xs, ys = [], []
        for wl in wavelengths:
            rays = optic.trace(hx, hy, wl, rings, "hexapolar")
            keep = be.to_numpy(rays.i) > 0
            xs.append(be.to_numpy(rays.x)[keep])
            ys.append(be.to_numpy(rays.y)[keep])
        x, y = np.concatenate(xs), np.concatenate(ys)
        if x.size:
            values.append(
                float(np.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2)))
            )
    return float(np.mean(values)) if values else math.nan


def _focus_z(optic: Optic, wavelength: float) -> float:
    """Axial position of the paraxial focus at ``wavelength``."""
    surfaces = optic.surfaces
    y, u = optic.paraxial.marginal_ray()
    y0, u0 = np.ravel(be.to_numpy(y))[0], np.ravel(be.to_numpy(u))[0]
    if optic.object_surface.is_infinite:
        path = surfaces.build_paraxial_path()
        z0 = float(np.ravel(be.to_numpy(path.axial_positions))[1]) - 10.0
    else:
        z0 = float(np.ravel(be.to_numpy(optic.object_surface.geometry.cs.z))[0])
    ya, ua = optic.paraxial.trace_generic(y0, u0, z0, wavelength)
    ya, ua = np.ravel(be.to_numpy(ya)), np.ravel(be.to_numpy(ua))
    z_image = float(np.ravel(be.to_numpy(surfaces[-1].geometry.cs.z))[0])
    return z_image - float(ya[-1] / ua[-2])


def _lateral(optic: Optic, wavelength: float, field: tuple[float, float]) -> float:
    rays = optic.trace(field[0], field[1], wavelength, 1, "hexapolar")
    return float(np.ravel(be.to_numpy(rays.y))[0])


def chromatic(optic: Optic) -> tuple[float, float, float]:
    """Return ``(axial, lateral, secondary)`` colour of the design.

    * axial: ``z_focus(lambda_min) - z_focus(lambda_max)`` (paraxial marginal ray).
    * lateral: image height of the real chief ray at the largest field,
      ``y(lambda_min) - y(lambda_max)`` in the fixed image plane.
    * secondary: ``z_focus(primary) - mean(z_focus(min), z_focus(max))``.

    Values that need more wavelengths than the optic has are NaN.
    """
    wls = [float(w) for w in optic.wavelengths.get_wavelengths()]
    lo, hi, primary = min(wls), max(wls), float(optic.primary_wavelength)
    if lo == hi:
        return math.nan, math.nan, math.nan
    z_lo, z_hi = _focus_z(optic, lo), _focus_z(optic, hi)
    axial = z_lo - z_hi
    secondary = (
        _focus_z(optic, primary) - 0.5 * (z_lo + z_hi)
        if lo < primary < hi
        else math.nan
    )
    fields = _fields(optic, True)
    field = fields[-1]
    lateral = (
        _lateral(optic, lo, field) - _lateral(optic, hi, field)
        if math.hypot(*field) > 0
        else math.nan
    )
    return axial, lateral, secondary


def _merit(optic: Optic, operands: list[dict], metadata: dict) -> float:
    from optiland.optimization import OptimizationProblem

    from .optimization_jobs import add_operands

    problem = OptimizationProblem()
    add_operands(problem, optic, operands, metadata)
    value = float(np.sum(be.to_numpy(problem.residual_vector()) ** 2))
    if not math.isfinite(value):
        raise ValueError("The merit function is not finite.")
    return value


def wfe_rms(optic: Optic, fields: list, rings: int) -> float:
    """Return the RMS wavefront error (waves) at the primary wavelength."""
    from optiland.wavefront import OPD

    values = [
        float(np.ravel(be.to_numpy(OPD(optic, f, "primary", rings).rms()))[0])
        for f in fields
    ]
    return float(np.mean(values)) if values else math.nan


def _measure(
    optic: Optic, operands: list[dict], metadata: dict, request: PreviewRequest
) -> dict[str, Any]:
    coarse = request.fidelity == "coarse"
    rings = COARSE_RINGS if coarse else FULL_RINGS
    fields, wls = _fields(optic, coarse), _wavelengths(optic, coarse)
    out: dict[str, Any] = {"note": None, "spot": math.nan, "merit": None}
    if operands:
        try:
            out["merit"] = _merit(optic, operands, metadata)
        except Exception as error:
            logger.debug("Merit unavailable.", exc_info=True)
            out["note"] = f"merit unavailable ({type(error).__name__}); showing spot"
    if out["merit"] is None:
        out["spot"] = spot_rms(optic, fields, wls, rings)
    out["colour"] = chromatic(optic)
    return out


def prepare_material_preview(snapshot, parameters, progress, cancelled) -> dict:
    """Trace the design before and after a glass swap.

    Args:
        snapshot: ``OpticSnapshot`` of the active design.
        parameters: ``{"request": PreviewRequest, "operands": list[dict],
            "operand_metadata": dict}``; the last two are optional and enable the
            merit headline.
        progress: Calculation progress callback.
        cancelled: Cancellation event.

    Returns:
        ``{"result": PreviewResult}``. Errors are returned in ``result.error``;
        only cancellation propagates.
    """
    request: PreviewRequest = parameters["request"]
    result = PreviewResult(
        generation=request.generation,
        coarse=request.fidelity == "coarse",
        compensated=request.compensation is Compensation.POWER_REFOCUS,
    )
    operands = list(parameters.get("operands") or [])
    metadata = parameters.get("operand_metadata") or {}
    try:
        check_cancelled(cancelled)
        progress("Preparing material preview", 0, 3)
        base = dataclasses.replace(snapshot, backend=BackendConfig()).restore()
        base.updater.update()
        candidate, notes, _flags = substitute(
            base, dict(request.swaps), request.compensation, request.powers
        )
        result.notes = tuple(notes)
        check_cancelled(cancelled)
        progress("Tracing current design", 1, 3)
        before = _measure(base, operands, metadata, request)
        check_cancelled(cancelled)
        progress("Tracing candidate", 2, 3)
        after = _measure(candidate, operands, metadata, request)
        if before["merit"] is not None and after["merit"] is not None:
            result.headline_name = "Merit"
            result.headline_before, result.headline_after = (
                before["merit"],
                after["merit"],
            )
        else:
            result.headline_name = "RMS spot"
            if before["merit"] is not None:
                before["spot"] = spot_rms(
                    base,
                    _fields(base, result.coarse),
                    _wavelengths(base, result.coarse),
                    COARSE_RINGS if result.coarse else FULL_RINGS,
                )
            if after["merit"] is not None:
                after["spot"] = spot_rms(
                    candidate,
                    _fields(candidate, result.coarse),
                    _wavelengths(candidate, result.coarse),
                    COARSE_RINGS if result.coarse else FULL_RINGS,
                )
            result.headline_before, result.headline_after = (
                before["spot"],
                after["spot"],
            )
        extra = [n for n in (before["note"], after["note"]) if n]
        if extra:
            result.notes += (extra[0],)
        result.d_axial, result.d_lateral, result.d_secondary = (
            a - b for a, b in zip(after["colour"], before["colour"], strict=True)
        )
        if not result.coarse:
            check_cancelled(cancelled)
            progress("Wavefront error", 3, 3)
            result.wfe_after = wfe_rms(candidate, _fields(candidate, False), FULL_RINGS)
    except CalculationCancelled:
        raise
    except Exception as error:
        logger.debug("Material preview failed.", exc_info=True)
        result.error = f"{type(error).__name__}: {error}"[:2000]
    return {"result": result}
