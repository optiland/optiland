"""GUI layout sampling with an explicit chief identity and physical paths."""

from __future__ import annotations

import math

import numpy as np

import optiland.backend as be
from optiland.distribution import create_distribution
from optiland.utils import resolve_fields
from optiland.visualization.system.ray_path import (
    neutral_reference_mask,
    physical_ray_path,
)
from optiland_gui.services.job_records import check_cancelled

#: Visible wavelength bounds in nanometres for physical ray coloring.
WAVELENGTH_MIN_NM = 380.0
WAVELENGTH_MAX_NM = 780.0


def wavelength_to_srgb(
    wavelength_um: float,
) -> tuple[tuple[float, float, float], str]:
    """Map a wavelength in micrometres to ``((r, g, b), linestyle)``.

    Visible wavelengths (380-780 nm) map to an approximate physical sRGB hue
    with a solid ``"-"`` line style. UV (``< 380 nm``) clamps to violet and IR
    (``> 780 nm``) clamps to deep red, both with a dashed ``"--"`` line style.

    Args:
        wavelength_um: Wavelength in micrometres (e.g. ``0.5876``).

    Returns:
        ``((r, g, b), linestyle)`` where ``r, g, b`` are floats in ``[0.0, 1.0]``
        and ``linestyle`` is ``"-"`` or ``"--"``.
    """
    nm = float(wavelength_um) * 1000.0
    if not math.isfinite(nm):
        nm = 550.0
        linestyle = "-"
    else:
        linestyle = "--" if (nm < WAVELENGTH_MIN_NM or nm > WAVELENGTH_MAX_NM) else "-"
        nm = min(max(nm, WAVELENGTH_MIN_NM), WAVELENGTH_MAX_NM)

    if nm < 440.0:
        r, g, b = -(nm - 440.0) / 60.0, 0.0, 1.0
    elif nm < 490.0:
        r, g, b = 0.0, (nm - 440.0) / 50.0, 1.0
    elif nm < 510.0:
        r, g, b = 0.0, 1.0, -(nm - 510.0) / 20.0
    elif nm < 580.0:
        r, g, b = (nm - 510.0) / 70.0, 1.0, 0.0
    elif nm < 645.0:
        r, g, b = 1.0, -(nm - 645.0) / 65.0, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0

    if nm < 420.0:
        factor = 0.3 + 0.7 * (nm - WAVELENGTH_MIN_NM) / 40.0
    elif nm > 700.0:
        factor = 0.3 + 0.7 * (WAVELENGTH_MAX_NM - nm) / 80.0
    else:
        factor = 1.0

    rgb = tuple(min(1.0, max(0.0, (max(c, 0.0) * factor) ** 0.8)) for c in (r, g, b))
    return (rgb[0], rgb[1], rgb[2]), linestyle


def ray_counts(distribution):
    """Supported total rays per field, including the chief."""
    if distribution in ("line_x", "line_y"):
        return tuple(range(1, 102, 2))
    if distribution == "hexapolar":
        return tuple(1 + 3 * n * (n + 1) for n in range(6))
    if distribution in ("random", "ring"):
        return tuple(range(1, 102))
    raise ValueError(f"Unsupported layout distribution: {distribution}")


def normalize_ray_count(count, distribution):
    """Round up to a supported bundle, clamped at the GUI's sampling limit."""
    counts = ray_counts(distribution)
    return next((value for value in counts if value >= count), counts[-1])


def layout_pupil(count, distribution):
    """Return pupil coordinates and the single chief index for this layout."""
    count = normalize_ray_count(count, distribution)
    if count == 1:
        return be.zeros(1), be.zeros(1), 0
    sample = create_distribution(distribution)
    if distribution == "hexapolar":
        sample.generate_points(ray_counts(distribution).index(count))
        return sample.x, sample.y, 0
    if distribution in ("random", "ring"):
        sample.generate_points(count - 1)
        return (
            be.concatenate((be.zeros(1), sample.x)),
            be.concatenate((be.zeros(1), sample.y)),
            0,
        )
    sample.generate_points(count)
    chief = count // 2
    # Some backend linspace implementations leave a tiny residual at zero.
    center = be.arange(count) == chief
    return be.where(center, 0.0, sample.x), be.where(center, 0.0, sample.y), chief


def trace_layout_rays(
    rays,
    count,
    distribution,
    progress,
    cancelled,
    *,
    color_mode: str = "field",
):
    """Trace an owned model; retain chief identity through gaps and blocking."""
    optic = rays.optic
    neutral = neutral_reference_mask(list(optic.surfaces))
    fields = list(resolve_fields(optic, "all"))
    paths = []

    if color_mode == "wavelength":
        raw_waves = getattr(getattr(optic, "wavelengths", None), "wavelengths", ())
        wavelengths = [float(w.value) for w in raw_waves] or [
            float(optic.primary_wavelength)
        ]
        jobs = [
            (wl_index, field, wl_um, *wavelength_to_srgb(wl_um))
            for wl_index, wl_um in enumerate(wavelengths)
            for field in fields
        ]
    else:
        primary = float(optic.primary_wavelength)
        jobs = [
            (field_index, field, primary, None, "-")
            for field_index, field in enumerate(fields)
        ]

    total_jobs = max(1, len(jobs))
    for job_index, (color_index, field, wavelength, color, linestyle) in enumerate(
        jobs
    ):
        check_cancelled(cancelled)
        progress("Tracing layout rays", job_index, total_jobs)
        px, py, chief = layout_pupil(count, distribution)
        if len(px) == 1:
            # Auto-sized glass still needs an outline when only its central ray
            # is displayed. These four rim probes size outlines only.
            optic.trace_generic(
                *field.coord,
                Px=be.array([1.0, -1.0, 0.0, 0.0]),
                Py=be.array([0.0, 0.0, 1.0, -1.0]),
                wavelength=wavelength,
            )
            rays._process_traced_rays()
            check_cancelled(cancelled)
        optic.trace_generic(*field.coord, Px=px, Py=py, wavelength=wavelength)
        rays._process_traced_rays()
        x, y, z, intensity = (
            be.to_numpy(values) for values in (rays.x, rays.y, rays.z, rays.i)
        )
        for index in range(len(px)):
            path = physical_ray_path(
                np.column_stack((x[:, index], y[:, index], z[:, index])),
                intensity[:, index],
                neutral,
            )
            entry = {
                "xyz": path,
                "chief": index == chief,
                "field": field.coord,
                "color_index": color_index,
                "linestyle": linestyle,
                "wavelength": wavelength,
            }
            if color is not None:
                entry["color"] = color
            paths.append(entry)
    check_cancelled(cancelled)
    return paths
