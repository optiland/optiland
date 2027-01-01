"""Worker-side calculations for the Dash workspace.

One job restores the detached prescription once and returns plain numbers and
arrays only: a first-order summary, a 2D layout, a spot diagram, an FFT MTF and
an optional merit summary. Every section is computed independently, so a
failure in one (for example an optic without an aperture) is reported for that
card alone and never hides the others.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland_gui.services._dash_health import (  # noqa: F401 (re-exported)
    HEALTH_RINGS,
    THIN_EDGE_MM,
    _check,
    _thin_edges,
    health_summary,
)
from optiland_gui.services.job_records import check_cancelled
from optiland_gui.services.model_initialization import update_keeping_folded_apertures

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from optiland_gui.services.job_records import OpticSnapshot

logger = logging.getLogger(__name__)


SECTIONS = (
    "first_order",
    "system",
    "layout",
    "spot",
    "mtf",
    "merit",
    "health",
    "hero",
)

#: Spatial frequency (cycles/mm) at which the hero MTF tile is read. It is fixed
#: so that the value stays comparable across edits that change the cutoff.
HERO_MTF_FREQUENCY = 30.0


def _scalar(value) -> float | None:
    """Return ``value`` as a finite float, or ``None`` if it is not one."""
    try:
        result = float(np.asarray(be.to_numpy(value)).ravel()[0])
    except Exception:
        logger.debug("Not a scalar.", exc_info=True)
        return None
    return result if math.isfinite(result) else None


def first_order_summary(optic) -> dict:
    """Collect the paraxial first-order properties of ``optic``.

    Args:
        optic: A restored optical system.

    Returns:
        A dict of floats (``None`` where a quantity is undefined). ``epl`` is
        measured from the first surface and ``xpl`` from the image surface, as
        :class:`~optiland.paraxial.Paraxial` defines them.
    """
    paraxial = optic.paraxial
    values = {
        "efl": paraxial.f2,
        "fno": paraxial.FNO,
        "epl": paraxial.EPL,
        "epd": paraxial.EPD,
        "xpl": paraxial.XPL,
        "xpd": paraxial.XPD,
    }
    result = {}
    for key, getter in values.items():
        try:
            result[key] = _scalar(getter())
        except Exception:
            logger.debug("No first-order value.", exc_info=True)
            result[key] = None
    result["ttl"] = _scalar(optic.total_track)
    # Back focal length: last real surface to the image surface.
    try:
        z = np.asarray(be.to_numpy(optic.surfaces.positions)).ravel()
        result["bfl"] = float(z[-1] - z[-2]) if len(z) > 2 else None
    except Exception:
        logger.debug("No back focal length.", exc_info=True)
        result["bfl"] = None
    # Image-space numerical aperture from the paraxial marginal-ray slope.
    try:
        _, ua = paraxial.marginal_ray()
        n_image = float(
            np.asarray(be.to_numpy(optic.surfaces.n(optic.primary_wavelength)))[-1]
        )
        result["na"] = abs(n_image * float(np.asarray(be.to_numpy(ua))[-1].ravel()[0]))
    except Exception:
        logger.debug("No numerical aperture.", exc_info=True)
        result["na"] = None
    try:
        y_chief, _ = paraxial.chief_ray()
        result["image_height"] = abs(_scalar(y_chief[-1]))
    except Exception:
        logger.debug("No image height.", exc_info=True)
        result["image_height"] = None
    result["max_field"] = _scalar(optic.fields.max_field)
    return result


def system_summary(optic) -> dict:
    """Describe the aperture, fields and wavelengths of ``optic``."""
    wavelengths = [
        {
            "value": float(w.value),
            "weight": float(w.weight),
            "primary": bool(w.is_primary),
        }
        for w in optic.wavelengths.wavelengths
    ]
    fields = [
        (float(be.to_numpy(f.x)), float(be.to_numpy(f.y))) for f in optic.fields.fields
    ]
    field_type = getattr(optic.fields.field_definition, "__class__", type(None))
    aperture = optic.aperture
    return {
        "wavelengths": wavelengths,
        "fields": fields,
        "field_type": field_type.__name__.replace("Field", "").lower(),
        "aperture_type": getattr(aperture, "ap_type", None) if aperture else None,
        "aperture_value": _scalar(aperture.value) if aperture else None,
        "num_surfaces": int(optic.surfaces.num_surfaces),
    }


def spot_summary(optic, num_rings: int = 5) -> dict:
    """Return primary-wavelength spot points per field, in micrometres.

    The RMS radius of a field that lost rays is NaN. Its readers do not see the
    warning of the analysis, and the remaining rays can look better than the lens.
    """
    from optiland.analysis import SpotDiagram

    analysis = SpotDiagram(
        optic, wavelengths="primary", num_rings=num_rings, coordinates="local"
    )
    fields = []
    rms = analysis.rms_spot_radius()
    centered = analysis._center_spots(analysis.data)
    for index, field in enumerate(analysis.fields):
        data = centered[index][0]
        fields.append(
            {
                "field": tuple(float(v) for v in field.coord),
                "x": np.asarray(be.to_numpy(data.x), dtype=float) * 1000.0,
                "y": np.asarray(be.to_numpy(data.y), dtype=float) * 1000.0,
                "rms": float("nan")
                if analysis.lost_rays[index][0]
                else float(rms[index][0]) * 1000.0,
            }
        )
    return {"fields": fields}


def mtf_summary(optic, num_rays: int = 64) -> dict:
    """Return tangential/sagittal FFT MTF curves for each field."""
    from optiland.mtf import FFTMTF

    analysis = FFTMTF(optic, num_rays=num_rays)
    curves = []
    for index, field in enumerate(analysis.resolved_fields):
        axis = np.asarray(be.to_numpy(analysis.freq[index]), dtype=float)
        tangential, sagittal = analysis.mtf[index]
        curves.append(
            {
                "field": (float(field[0]), float(field[1])),
                "freq": axis,
                "tangential": np.asarray(be.to_numpy(tangential), dtype=float),
                "sagittal": np.asarray(be.to_numpy(sagittal), dtype=float),
            }
        )
    return {"curves": curves, "cutoff": float(analysis.max_freq)}


def merit_summary(optic, operands: list[dict], metadata: dict) -> dict | None:
    """Return the merit value and the largest operand contributions."""
    if not operands:
        return None
    from optiland.optimization import OptimizationProblem
    from optiland_gui.services.optimization_jobs import add_operands

    problem = OptimizationProblem()
    add_operands(problem, optic, operands, metadata)
    residuals = np.asarray(be.to_numpy(problem.residual_vector()), dtype=float)
    squared = residuals**2
    total = float(squared.sum())
    if not math.isfinite(total):
        raise ValueError("The merit function is not finite.")
    order = np.argsort(squared)[::-1][:3]
    top = [
        {
            "label": f"{i + 1}. {operands[i].get('type', 'operand')}",
            "share": float(100.0 * squared[i] / total) if total > 0 else 0.0,
        }
        for i in order
    ]
    return {"merit": total, "count": len(operands), "top": top}


def hero_summary(result: dict) -> dict:
    """Pick the headline numbers from already computed Dash sections.

    Args:
        result: The partially filled Dash result (``first_order``, ``spot`` and
            ``mtf`` entries may be ``None`` if their section failed).

    Returns:
        A dict of floats or ``None``: ``efl``, ``fno``, ``na``, ``field``,
        ``ttl``, ``bfl``, ``rms_axis`` and ``rms_edge`` (RMS spot radius in
        micrometres at the first and last field) and ``mtf`` (mean of the
        tangential and sagittal MTF on axis at :data:`HERO_MTF_FREQUENCY`).
    """
    first = result.get("first_order") or {}
    hero = {
        "efl": first.get("efl"),
        "fno": first.get("fno"),
        "na": first.get("na"),
        "field": first.get("max_field"),
        "ttl": first.get("ttl"),
        "bfl": first.get("bfl"),
        "rms_axis": None,
        "rms_edge": None,
        "mtf": None,
    }
    spot = result.get("spot")
    if spot and spot["fields"]:
        hero["rms_axis"] = spot["fields"][0]["rms"]
        hero["rms_edge"] = spot["fields"][-1]["rms"]
    mtf = result.get("mtf")
    if mtf and mtf["curves"]:
        curve = mtf["curves"][0]
        mean = 0.5 * (curve["tangential"] + curve["sagittal"])
        hero["mtf"] = float(np.interp(HERO_MTF_FREQUENCY, curve["freq"], mean, right=0))
    return hero


def prepare_dash(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Compute every Dash section for one detached optical system.

    Args:
        snapshot: Detached prescription.
        parameters: ``{"operands": [...], "operand_metadata": {...}}``.
        progress: Worker progress reporter.
        cancelled: Cancellation flag, checked between sections.

    Returns:
        ``{section: data}`` plus ``"errors": {section: message}``.
    """
    from optiland_gui.services.layout_tasks import prepare_2d

    progress("Restoring optical snapshot")
    optic = snapshot.restore()
    update_keeping_folded_apertures(optic)
    result: dict = {"errors": {}}
    jobs = {
        "first_order": lambda: first_order_summary(optic),
        "system": lambda: system_summary(optic),
        "layout": lambda: prepare_2d(
            snapshot,
            {"num_rays": 3, "distribution": "line_y"},
            lambda *a, **k: None,
            cancelled,
        ),
        "spot": lambda: spot_summary(optic),
        "mtf": lambda: mtf_summary(optic),
        "merit": lambda: merit_summary(
            optic,
            parameters.get("operands", []),
            parameters.get("operand_metadata", {}),
        ),
        "health": lambda: health_summary(optic),
        "hero": lambda: hero_summary(result),
    }
    for index, (name, job) in enumerate(jobs.items()):
        check_cancelled(cancelled)
        progress(f"Computing {name.replace('_', ' ')}", index, len(jobs))
        try:
            result[name] = job()
        except Exception as error:
            from optiland_gui.services.job_records import CalculationCancelled

            if isinstance(error, CalculationCancelled):
                raise
            logger.debug("Dash card %s failed.", name, exc_info=True)
            result[name] = None
            result["errors"][name] = f"{type(error).__name__}: {error}"[:300]
    return result
