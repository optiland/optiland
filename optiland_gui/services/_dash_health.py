"""Design-sanity checks of the Dash health chips.

Worker-side only. ``optiland_gui.services.dash_tasks`` re-exports
:func:`health_summary` and its constants.
"""

from __future__ import annotations

import logging

import numpy as np

import optiland.backend as be
from optiland_gui.services.model_initialization import update_keeping_folded_apertures

logger = logging.getLogger(__name__)

#: Number of hexapolar rings traced per field for the health checks.
HEALTH_RINGS = 6
#: Edge thickness (mm) below which a lens element is reported as thin.
THIN_EDGE_MM = 0.5


def _check(
    key: str,
    label: str,
    level: str,
    detail: str,
    surfaces: list[int] | None = None,
) -> dict:
    return {
        "key": key,
        "label": label,
        "level": level,
        "detail": detail,
        "surfaces": list(surfaces) if surfaces else [],
    }


def _first_affected_surfaces(mask: np.ndarray) -> set[int]:
    """Return surface indices where rays first satisfy *mask*."""
    affected: set[int] = set()
    if mask.ndim != 2 or not mask.any():
        return affected
    for ray_idx in range(mask.shape[1]):
        hits = np.flatnonzero(mask[:, ray_idx])
        if hits.size > 0:
            affected.add(int(hits[0]))
    return affected


def _ray_survey(optic, count: int, wavelength: float):
    """Trace every field and collect lost rays and the clear-aperture footprint.

    Args:
        optic: A restored optical system.
        count: Number of surfaces.
        wavelength: Primary wavelength in micrometres.

    Returns:
        ``(total, lost, failed, footprint)``: traced rays, rays blocked by an
        aperture, rays that failed outright, and the largest ray radius at each
        surface.
    """
    total = lost = failed = 0
    footprint = np.zeros(count)
    clipped_surfaces: set[int] = set()
    failed_surfaces: set[int] = set()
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
        if clipped.any():
            clipped_surfaces.update(
                _first_affected_surfaces((weight <= 0) & np.isfinite(weight))
            )
        if broken.any():
            broken_mask = ~np.isfinite(weight) | ~np.isfinite(x) | ~np.isfinite(y)
            failed_surfaces.update(_first_affected_surfaces(broken_mask))
        radius = np.hypot(x, y)
        radius[:, broken | clipped] = np.nan
        with np.errstate(all="ignore"):
            footprint = np.fmax(footprint, np.nanmax(radius, axis=1))
    return (
        total,
        lost,
        failed,
        np.nan_to_num(footprint),
        sorted(clipped_surfaces),
        sorted(failed_surfaces),
    )


def _vignetting_check(lost: int, total: int, surfaces: list[int] | None = None) -> dict:
    """Judge the share of rays blocked by a physical aperture."""
    share = 100.0 * lost / total
    return _check(
        "vignetting",
        "Vignetting",
        "ok" if lost == 0 else ("warn" if share <= 25 else "bad"),
        "No rays are clipped by surface apertures."
        if lost == 0
        else f"{lost} of {total} traced rays ({share:.1f}%) are blocked "
        "by a physical aperture.",
        surfaces=surfaces if lost > 0 else [],
    )


def _ray_failure_check(
    failed: int, total: int, surfaces: list[int] | None = None
) -> dict:
    """Judge the share of rays that failed to reach the image."""
    return _check(
        "rays",
        "Ray failures",
        "ok" if failed == 0 else ("warn" if failed / total < 0.05 else "bad"),
        "All traced rays reach the image surface."
        if failed == 0
        else f"{failed} of {total} traced rays failed (total internal "
        "reflection or a surface miss).",
        surfaces=surfaces if failed > 0 else [],
    )


def _negative_gap_check(z, count: int) -> dict:
    """Report surface gaps with a negative thickness."""
    bad_indices = [i for i in range(1, count - 2) if z[i + 1] - z[i] < 0]
    negative = [f"{i}\u2192{i + 1}: {z[i + 1] - z[i]:.3g} mm" for i in bad_indices]
    return _check(
        "thickness",
        "Negative thickness",
        "bad" if negative else "ok",
        "Negative gaps (surface\u2192surface): " + "; ".join(negative)
        if negative
        else "All thicknesses are positive.",
        surfaces=bad_indices,
    )


def _edge_check(thin: list[tuple[int, float]]) -> dict:
    """Report glass gaps thinner than :data:`THIN_EDGE_MM`."""
    worst = min((edge for _, edge in thin), default=None)
    level = "ok"
    if worst is not None:
        level = "bad" if worst <= 0 else "warn"
    return _check(
        "edge",
        "Thin edge",
        level,
        "Every element has an edge thicker than "
        f"{THIN_EDGE_MM:g} mm (clear aperture from the ray footprint)."
        if level == "ok"
        else "Edge thickness below "
        f"{THIN_EDGE_MM:g} mm: "
        + "; ".join(f"{i}\u2192{i + 1}: {e:.3g} mm" for i, e in thin),
        surfaces=[i for i, _ in thin],
    )


def _thickness_checks(optic, surfaces: list, footprint) -> list[dict]:
    """Return the gap and edge thickness checks; not for mirror systems."""
    count = len(surfaces)
    z = np.asarray(be.to_numpy(optic.surfaces.positions), dtype=float).ravel()
    checks = [_negative_gap_check(z, count)]
    thin = _thin_edges(optic, surfaces, z, footprint)
    if thin is not None:
        checks.append(_edge_check(thin))
    return checks


def _glass_check(optic, surfaces: list) -> dict | None:
    """Check that the glass data covers every system wavelength.

    Returns:
        The check, or None if no material publishes a valid range.
    """
    outside = []
    bad_surfaces: list[int] = []
    known = False
    wavelengths = [float(w.value) for w in optic.wavelengths.wavelengths]
    for index, surface in enumerate(surfaces):
        material = getattr(surface, "material_post", None)
        try:
            limits = material.spectral_range("n") if material is not None else None
        except Exception:
            logger.debug("No spectral range for a glass.", exc_info=True)
            limits = None
        if not limits:
            continue
        known = True
        bad = [w for w in wavelengths if not limits[0] <= w <= limits[1]]
        if bad:
            bad_surfaces.append(index)
            outside.append(
                f"surface {index}: {', '.join(f'{w:g}' for w in bad)} \u00b5m outside "
                f"{limits[0]:g}\u2013{limits[1]:g} \u00b5m"
            )
    if not known:
        return None
    return _check(
        "glass",
        "Glass range",
        "bad" if outside else "ok",
        "Index data covers every system wavelength."
        if not outside
        else "Wavelengths outside the glass data: " + "; ".join(outside),
        surfaces=bad_surfaces,
    )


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
    total, lost, failed, footprint, clipped_surfaces, failed_surfaces = _ray_survey(
        optic, count, wavelength
    )
    if total:
        checks.append(_vignetting_check(lost, total, clipped_surfaces))
        checks.append(_ray_failure_check(failed, total, failed_surfaces))
    if not reflective and count > 3:
        checks.extend(_thickness_checks(optic, surfaces, footprint))
    glass = _glass_check(optic, surfaces)
    if glass is not None:
        checks.append(glass)
    return checks


def prepare_health(snapshot, parameters, progress, cancelled) -> list[dict]:
    """Compute health summary checks for one detached optical system.

    Args:
        snapshot: Detached optical prescription.
        parameters: Unused worker parameters dict.
        progress: Worker progress callback.
        cancelled: Cancellation event.

    Returns:
        List of health check dicts from :func:`health_summary`.
    """
    from optiland_gui.services.job_records import check_cancelled

    progress("Checking system health")
    optic = snapshot.restore()
    update_keeping_folded_apertures(optic)
    check_cancelled(cancelled)
    return health_summary(optic)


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
            logger.debug("No refractive index for a gap.", exc_info=True)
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
