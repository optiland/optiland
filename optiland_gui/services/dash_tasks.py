"""Worker-side calculations for the Dash workspace.

One job restores the detached prescription once and returns plain numbers and
arrays only: a first-order summary, a 2D layout, a spot diagram, an FFT MTF and
an optional merit summary. Every section is computed independently, so a
failure in one (for example an optic without an aperture) is reported for that
card alone and never hides the others.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland_gui.services.job_records import check_cancelled

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from optiland_gui.services.job_records import OpticSnapshot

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

#: Number of hexapolar rings traced per field for the health checks.
HEALTH_RINGS = 6
#: Edge thickness (mm) below which a lens element is reported as thin.
THIN_EDGE_MM = 0.5


def _scalar(value) -> float | None:
    """Return ``value`` as a finite float, or ``None`` if it is not one."""
    try:
        result = float(np.asarray(be.to_numpy(value)).ravel()[0])
    except Exception:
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
            result[key] = None
    result["ttl"] = _scalar(optic.total_track)
    # Back focal length: last real surface to the image surface.
    try:
        z = np.asarray(be.to_numpy(optic.surfaces.positions)).ravel()
        result["bfl"] = float(z[-1] - z[-2]) if len(z) > 2 else None
    except Exception:
        result["bfl"] = None
    # Image-space numerical aperture from the paraxial marginal-ray slope.
    try:
        _, ua = paraxial.marginal_ray()
        n_image = float(
            np.asarray(be.to_numpy(optic.surfaces.n(optic.primary_wavelength)))[-1]
        )
        result["na"] = abs(n_image * float(np.asarray(be.to_numpy(ua))[-1].ravel()[0]))
    except Exception:
        result["na"] = None
    try:
        y_chief, _ = paraxial.chief_ray()
        result["image_height"] = abs(_scalar(y_chief[-1]))
    except Exception:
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
    """Return primary-wavelength spot points per field, in micrometres."""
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
                "rms": float(rms[index][0]) * 1000.0,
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


def _check(key: str, label: str, level: str, detail: str) -> dict:
    return {"key": key, "label": label, "level": level, "detail": detail}


def health_summary(optic) -> list[dict]:
    """Run the cheap design-sanity checks that can be decided reliably.

    Checks are only reported when they apply: the thickness checks are skipped
    for systems with mirrors (negative gaps are legitimate there) and the glass
    range check needs at least one material that publishes a valid range.

    Args:
        optic: A restored optical system.

    Returns:
        A list of ``{"key", "label", "level", "detail"}`` where ``level`` is
        ``"ok"``, ``"warn"`` or ``"bad"``.
    """
    surfaces = list(optic.surfaces.surfaces)
    count = len(surfaces)
    reflective = any(
        getattr(getattr(s, "interaction_model", None), "is_reflective", False)
        for s in surfaces
    )
    checks: list[dict] = []
    wavelength = float(optic.primary_wavelength)

    # Real-ray survey over all fields: lost rays and clear-aperture footprint.
    total = lost = failed = 0
    footprint = np.zeros(count)
    for hx, hy in optic.fields.get_field_coords():
        optic.trace(hx, hy, wavelength, HEALTH_RINGS, "hexapolar")
        x = np.asarray(be.to_numpy(optic.surfaces.x), dtype=float)
        y = np.asarray(be.to_numpy(optic.surfaces.y), dtype=float)
        weight = np.asarray(be.to_numpy(optic.surfaces.intensity), dtype=float)
        final = weight[-1]
        broken = ~np.isfinite(final) | ~np.isfinite(x[-1]) | ~np.isfinite(y[-1])
        clipped = ~broken & (final <= 0)
        total += final.size
        failed += int(broken.sum())
        lost += int(clipped.sum())
        radius = np.hypot(x, y)
        radius[:, broken | clipped] = np.nan
        with np.errstate(all="ignore"):
            footprint = np.fmax(footprint, np.nanmax(radius, axis=1))
    footprint = np.nan_to_num(footprint)
    if total:
        share = 100.0 * lost / total
        checks.append(
            _check(
                "vignetting",
                "Vignetting",
                "ok" if lost == 0 else ("warn" if share <= 25 else "bad"),
                "No rays are clipped by surface apertures."
                if lost == 0
                else f"{lost} of {total} traced rays ({share:.1f}%) are blocked "
                "by a physical aperture.",
            )
        )
        checks.append(
            _check(
                "rays",
                "Ray failures",
                "ok" if failed == 0 else ("warn" if failed / total < 0.05 else "bad"),
                "All traced rays reach the image surface."
                if failed == 0
                else f"{failed} of {total} traced rays failed (total internal "
                "reflection or a surface miss).",
            )
        )

    if not reflective and count > 3:
        z = np.asarray(be.to_numpy(optic.surfaces.positions), dtype=float).ravel()
        negative = [
            f"{i}\u2192{i + 1}: {z[i + 1] - z[i]:.3g} mm"
            for i in range(1, count - 2)
            if z[i + 1] - z[i] < 0
        ]
        checks.append(
            _check(
                "thickness",
                "Negative thickness",
                "bad" if negative else "ok",
                "Negative gaps (surface\u2192surface): " + "; ".join(negative)
                if negative
                else "All thicknesses are positive.",
            )
        )
        thin = _thin_edges(optic, surfaces, z, footprint)
        if thin is not None:
            worst = min((edge for _, edge in thin), default=None)
            level = "ok"
            if worst is not None:
                level = "bad" if worst <= 0 else "warn"
            checks.append(
                _check(
                    "edge",
                    "Thin edge",
                    level,
                    "Every element has an edge thicker than "
                    f"{THIN_EDGE_MM:g} mm (clear aperture from the ray footprint)."
                    if level == "ok"
                    else "Edge thickness below "
                    f"{THIN_EDGE_MM:g} mm: "
                    + "; ".join(f"{i}\u2192{i + 1}: {e:.3g} mm" for i, e in thin),
                )
            )

    outside = []
    known = False
    wavelengths = [float(w.value) for w in optic.wavelengths.wavelengths]
    for index, surface in enumerate(surfaces):
        material = getattr(surface, "material_post", None)
        try:
            limits = material.spectral_range("n") if material is not None else None
        except Exception:
            limits = None
        if not limits:
            continue
        known = True
        bad = [w for w in wavelengths if not limits[0] <= w <= limits[1]]
        if bad:
            outside.append(
                f"surface {index}: {', '.join(f'{w:g}' for w in bad)} \u00b5m outside "
                f"{limits[0]:g}\u2013{limits[1]:g} \u00b5m"
            )
    if known:
        checks.append(
            _check(
                "glass",
                "Glass range",
                "bad" if outside else "ok",
                "Index data covers every system wavelength."
                if not outside
                else "Wavelengths outside the glass data: " + "; ".join(outside),
            )
        )
    return checks


def _thin_edges(optic, surfaces, z, footprint) -> list[tuple[int, float]] | None:
    """Return ``(first_surface, edge_mm)`` for glass gaps thinner than the limit.

    ``None`` means the edge thickness could not be decided (no footprint).
    """
    wavelength = float(optic.primary_wavelength)
    result = []
    decided = False
    for i in range(1, len(surfaces) - 2):
        material = surfaces[i].material_post
        try:
            index = float(np.asarray(be.to_numpy(material.n(wavelength))).ravel()[0])
        except Exception:
            continue
        if index <= 1.0 + 1e-9:
            continue
        radius = float(max(footprint[i], footprint[i + 1]))
        if radius <= 0:
            continue

        def sag(surface, r: float = radius) -> float:
            value = surface.geometry.sag(be.array([r]), be.array([0.0]))
            return float(np.asarray(be.to_numpy(value)).ravel()[0])

        decided = True
        edge = (z[i + 1] + sag(surfaces[i + 1])) - (z[i] + sag(surfaces[i]))
        if edge < THIN_EDGE_MM:
            result.append((i, edge))
    return result if decided else None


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
    optic.updater.update()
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
            result[name] = None
            result["errors"][name] = f"{type(error).__name__}: {error}"[:300]
    return result
