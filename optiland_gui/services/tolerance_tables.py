"""Grade tables, targets and bulk merging for the tolerancing setup.

Everything here reads the optic and never changes it. Widgets are elsewhere;
only ``QSettings`` is used, to store the user's own tables.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Any

from optiland import backend as be
from optiland.materials.base import BaseMaterial
from optiland.tolerancing.presets import SCOPES
from optiland.tolerancing.registry import tolerance_registry

from ._grade_tables import (  # noqa: F401 (re-exported)
    _ENTRY_KEYS,
    EXAMPLE_TABLES_PATH,
    USER_TABLES_KEY,
    GradeTable,
    load_example_tables,
    load_user_tables,
    parse_table,
    prepare_table,
    save_user_tables,
)
from ._tolerance_merge import (  # noqa: F401 (re-exported)
    _TARGET_KEYS,
    ADD,
    BUCKETS,
    CONFLICT,
    UNCHANGED,
    UPDATE,
    MergeEntry,
    _same_limits,
    apply_merge,
    compute_merge,
    merge_key,
    rows_missing_from,
)
from .tolerancing_model import (  # noqa: F401 (DISTRIBUTIONS re-exported)
    DISTRIBUTIONS,
    ELEMENT_TYPES,
    ToleranceRow,
    validate_row,
)
from .tolerancing_units import UNITS, family_of  # noqa: F401 (re-exported)

logger = logging.getLogger(__name__)

#: Tolerance type to the name shown in the UI, in menu order.
TYPE_LABELS: dict[str, str] = {
    "radius": "Radius",
    "fringes": "Power (fringes)",
    "irregularity": "Irregularity",
    "conic": "Conic",
    "thickness": "Thickness",
    "index": "Index",
    "abbe": "Abbe number",
    "surface_tilt": "Surface tilt",
    "surface_decenter": "Surface decenter",
    "element_tilt": "Element tilt",
    "element_decenter": "Element decenter",
    "element_roll": "Element roll",
}

_PER_AXIS = {"surface_decenter", "surface_tilt", "element_decenter", "element_tilt"}


# ----------------------------------------------------------------------
# Lens geometry (read only)
# ----------------------------------------------------------------------
def _scalar(value: Any) -> float:
    return float(be.to_numpy(value).ravel()[0])


def _primary_wavelength(optic: Any) -> float:
    return _scalar(optic.wavelengths.primary_wavelength.value)


def is_air(material: Any, wavelength: float) -> bool:
    """Return whether a medium does not refract.

    Args:
        material: A material.
        wavelength: Wavelength in µm.
    """
    return abs(_scalar(material.n(wavelength)) - 1.0) < 1e-9


def material_name(surface: Any, wavelength: float) -> str:
    """Return a short name of the medium after a surface.

    Args:
        surface: A surface.
        wavelength: Wavelength in µm.
    """
    material = surface.material_post
    if is_air(material, wavelength):
        return "air"
    name = getattr(material, "name", None)
    return str(name) if name else f"n={_scalar(material.n(wavelength)):.3f}"


def _glass_after(optic: Any, wavelength: float) -> list[int]:
    surfaces = optic.surfaces
    return [
        k
        for k in range(1, surfaces.num_surfaces - 1)
        if not is_air(surfaces[k].material_post, wavelength)
    ]


def optical_surfaces(optic: Any) -> list[int]:
    """Return the refracting or reflecting surface numbers.

    Args:
        optic: The lens.
    """
    wavelength = _primary_wavelength(optic)
    surfaces = optic.surfaces
    numbers = []
    for k in range(1, surfaces.num_surfaces - 1):
        surface = surfaces[k]
        reflective = getattr(surface.interaction_model, "is_reflective", False)
        step = _scalar(surface.material_pre.n(wavelength)) - _scalar(
            surface.material_post.n(wavelength)
        )
        if reflective or abs(step) > 1e-12:
            numbers.append(k)
    return numbers


def elements(optic: Any) -> list[tuple[int, int]]:
    """Return ``(first, last)`` of each run of surfaces with glass between.

    Args:
        optic: The lens.
    """
    glass = set(_glass_after(optic, _primary_wavelength(optic)))
    runs, first = [], None
    for k in range(1, optic.surfaces.num_surfaces - 1):
        if k in glass and first is None:
            first = k
        elif k not in glass and first is not None:
            runs.append((first, k))
            first = None
    return runs


def _element_bases(optic: Any, tolerance_type: str) -> list[dict]:
    """Return one target per element (a run of glass surfaces)."""
    return [{"first": a, "last": b} for a, b in elements(optic)]


def _glass_bases(optic: Any, tolerance_type: str) -> list[dict]:
    """Return one target per surface followed by glass."""
    return [
        {"surface_number": k} for k in _glass_after(optic, _primary_wavelength(optic))
    ]


def _gap_bases(optic: Any, tolerance_type: str) -> list[dict]:
    """Return one target per gap next to an optical surface."""
    optical = set(optical_surfaces(optic))
    return [
        {"surface_number": k}
        for k in range(1, optic.surfaces.num_surfaces - 1)
        if k in optical or k + 1 in optical
    ]


def _surface_bases(optic: Any, tolerance_type: str) -> list[dict]:
    """Return one target per optical surface; curved ones for radius and conic."""
    numbers = optical_surfaces(optic)
    if tolerance_type in ("radius", "conic"):
        numbers = [
            k
            for k in numbers
            if math.isfinite(_scalar(optic.surfaces[k].geometry.radius))
        ]
    return [{"surface_number": k} for k in numbers]


#: Target builders by tolerance scope.
_SCOPE_BASES = {
    "element": _element_bases,
    "glass": _glass_bases,
    "gap": _gap_bases,
    "surface": _surface_bases,
}


def valid_targets(optic: Any, tolerance_type: str) -> list[tuple[str, dict]]:
    """Return the targets a tolerance type can be added to.

    Args:
        optic: The lens.
        tolerance_type: A tolerance registry key.

    Returns:
        ``(label, target keyword arguments)`` pairs.
    """
    make_bases = _SCOPE_BASES.get(SCOPES.get(tolerance_type))
    if make_bases is None:
        return []
    bases = make_bases(optic, tolerance_type)
    axes = ("x", "y") if tolerance_type in _PER_AXIS else (None,)
    result = []
    for base in bases:
        for axis in axes:
            target = dict(base) if axis is None else {**base, "axis": axis}
            result.append((target_label(target), target))
    return result


def target_label(target: dict) -> str:
    """Return e.g. ``"S3"``, ``"S2–4"`` or ``"S3 · x"``.

    Args:
        target: Target keyword arguments of a row.
    """
    if "first" in target:
        text = f"S{target['first']}–{target.get('last')}"
    else:
        text = f"S{target.get('surface_number', '?')}"
    return f"{text} · {target['axis']}" if target.get("axis") else text


def group_of(target: dict) -> tuple[int, int]:
    """Return the ``(first, last)`` surfaces a row is grouped under.

    Args:
        target: Target keyword arguments of a row.
    """
    if "first" in target:
        return int(target["first"]), int(target.get("last", target["first"]))
    number = int(target.get("surface_number", -1))
    return number, number


def group_title(optic: Any, group: tuple[int, int], count: int) -> str:
    """Return a group header such as ``"S3 · N-BK7 · 4 tolerances"``.

    Args:
        optic: The lens.
        group: ``(first, last)`` surface numbers.
        count: Number of rows in the group.
    """
    first, last = group
    name = f"S{first}" if first == last else f"S{first}–{last}"
    parts = [name]
    try:
        wavelength = _primary_wavelength(optic)
        glasses = [
            material_name(optic.surfaces[k], wavelength)
            for k in range(first, max(last, first + 1))
        ]
        parts.append("/".join(dict.fromkeys(glasses)))
    except Exception:  # a row may point outside the lens
        logger.debug("No glass names for a group.", exc_info=True)
    parts.append(f"{count} tolerance{'s' if count != 1 else ''}")
    return " · ".join(parts)


def phase_of(tolerance_type: str) -> int:
    """Return the application phase of a type, for sorting.

    Args:
        tolerance_type: A tolerance registry key.
    """
    if tolerance_type not in tolerance_registry:
        return 99
    return int(tolerance_registry.get(tolerance_type).phase)


#: Readers of the nominal a percentage unit refers to, by tolerance type.
_NOMINALS = {
    "radius": lambda surface: _scalar(surface.geometry.radius),
    "thickness": lambda surface: _scalar(surface.thickness),
    "abbe": lambda surface: _scalar(BaseMaterial._abbe_number(surface.material_post)),
    "index": lambda surface: _scalar(surface.material_post.n(0.5875618)),
}


def nominal_value(optic: Any, row_type: str, target: dict) -> float | None:
    """Return the nominal a percentage unit refers to, if the type has one.

    Args:
        optic: The lens.
        row_type: A tolerance registry key.
        target: Target keyword arguments.

    Returns:
        The radius, thickness, index or Abbe number, or None.
    """
    read = _NOMINALS.get(row_type)
    if read is None:
        return None
    try:
        value = read(optic.surfaces[target["surface_number"]])
    except Exception:  # no such target
        logger.debug("No nominal value.", exc_info=True)
        return None
    return value if math.isfinite(value) else None


def _limit_error(row: ToleranceRow) -> str | None:
    """Return why the limits of a row are unusable, or None."""
    if row.minus > row.plus:
        return "Lower limit exceeds the upper limit."
    if row.minus == 0 and row.plus == 0:
        return "Both limits are zero."
    return None


def _air_error(optic: Any, row: ToleranceRow, wavelength: float) -> str | None:
    """Return why an index or Abbe row has no glass to act on, or None."""
    if row.type not in ("index", "abbe"):
        return None
    number = row.target["surface_number"]
    if is_air(optic.surfaces[number].material_post, wavelength):
        return f"Surface S{number} is followed by air."
    return None


def _no_glass_error(optic: Any, row: ToleranceRow, wavelength: float) -> str | None:
    """Return why an element row covers no glass, or None."""
    if row.type not in ELEMENT_TYPES:
        return None
    glass = set(_glass_after(optic, wavelength))
    if glass & set(range(row.target["first"], row.target["last"])):
        return None
    return f"{target_label(row.target)} contains no glass."


def _target_error(optic: Any, row: ToleranceRow) -> str | None:
    """Return why the target of a row does not fit the lens, or None."""
    try:
        wavelength = _primary_wavelength(optic)
        return _air_error(optic, row, wavelength) or _no_glass_error(
            optic, row, wavelength
        )
    except Exception as exc:
        logger.debug("Invalid tolerance target.", exc_info=True)
        return f"Invalid target: {exc}"


def row_error(optic: Any, row: ToleranceRow) -> str | None:
    """Return why a row would be left out of a run, or None.

    Args:
        optic: The lens; only read.
        row: The tolerance.
    """
    return _limit_error(row) or _target_error(optic, row) or validate_row(optic, row)


def scale_percent_rows(
    rows: list[ToleranceRow],
    optic: Any,
    percents: dict[str, tuple[float, float]],
) -> tuple[list[ToleranceRow], list[str]]:
    """Turn placeholder limits into percentages of each row's nominal.

    Args:
        rows: Expanded rows.
        optic: The lens.
        percents: From ``prepare_table``.

    Returns:
        The rows and the descriptions of those skipped for lack of a nominal.
    """
    result, skipped = [], []
    for row in rows:
        if row.type not in percents:
            result.append(row)
            continue
        nominal = nominal_value(optic, row.type, row.target)
        if not nominal:
            skipped.append(
                f"{TYPE_LABELS.get(row.type, row.type)} "
                f"{target_label(row.target)}: no nominal value"
            )
            continue
        minus, plus = percents[row.type]
        scale = abs(nominal) / 100.0
        result.append(replace(row, minus=minus * scale, plus=plus * scale))
    return result, skipped
