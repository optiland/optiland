"""Scene builder for the glass map.

A pure function that turns the glass table, a palette and the design rows
into the JSON-ready dict every ``MapSurface`` consumes. See
``SPEC_materials_GUI_20261214.md`` section 8.2.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from optiland_gui.services.materials_model import GlassKind

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pandas as pd

    from optiland_gui.services.materials_model import DesignGlassRow, Palette

#: Projections the map offers.
PROJECTIONS = ("nd_vd", "pgf_vd")
#: Normal line of PgF against Vd: ``PgF = 0.6438 - 0.001682 * Vd``.
NORMAL_LINE_INTERCEPT = 0.6438
NORMAL_LINE_SLOPE = -0.001682

_AXES = {
    "nd_vd": {
        "x": {"key": "vd", "label": "Abbe number Vd", "reversed": True},
        "y": {"key": "nd", "label": "Refractive index nd", "reversed": False},
    },
    "pgf_vd": {
        "x": {"key": "vd", "label": "Abbe number Vd", "reversed": True},
        "y": {"key": "pgf", "label": "Partial dispersion PgF", "reversed": False},
    },
}


def _finite(value: Any) -> float | None:
    """Return a finite float or None."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def glass_key(name: str, catalog: str | None) -> str:
    """Return the map key ``"{catalog}/{name}"``."""
    return f"{catalog or ''}/{name}"


def build_scene(
    frame: pd.DataFrame,
    palette: Palette,
    rows: Iterable[DesignGlassRow] = (),
    projection: str = "nd_vd",
    focused: int | None = None,
) -> dict:
    """Build the scene dict of a projection.

    Args:
        frame: ``GlassTable.frame``.
        palette: Palette that decides ``in_palette``.
        rows: Design rows; each substitutable one with nd and Vd becomes a
            marker.
        projection: ``"nd_vd"`` or ``"pgf_vd"``.
        focused: Surface index of the focused marker, or None.

    Returns:
        ``{"projection", "points", "markers", "axes", "normal_line"}``. Points
        are ``{key, name, catalog, x, y, kind, in_palette, dpgf}``; glasses
        without nd (or Vd, or PgF in the PgF projection) are left out.

    Raises:
        ValueError: For an unknown projection.
    """
    if projection not in _AXES:
        raise ValueError(f"Unknown projection {projection!r}.")
    ycol = "nd" if projection == "nd_vd" else "pgf"
    catalogs = set(palette.catalogs)
    points: list[dict] = []
    pgf_by_key: dict[str, float] = {}
    sub = frame[frame["nd"].notna() & frame["vd"].notna() & frame[ycol].notna()]
    user_col = sub["provenance_nd"].to_numpy() if "provenance_nd" in sub else None
    for i, (name, catalog, x, y, dpgf) in enumerate(
        zip(
            sub["name"].to_numpy(),
            sub["catalog"].to_numpy(),
            sub["vd"].to_numpy(),
            sub[ycol].to_numpy(),
            sub["dpgf"].to_numpy(),
            strict=True,
        )
    ):
        x, y = _finite(x), _finite(y)
        if x is None or y is None:
            continue
        pair = (name, catalog)
        in_palette = (catalog in catalogs or pair in palette.include) and (
            pair not in palette.exclude
        )
        user = user_col is not None and user_col[i] == "user"
        points.append(
            {
                "key": glass_key(name, catalog),
                "name": name,
                "catalog": catalog,
                "x": x,
                "y": y,
                "kind": "user" if user else "catalog",
                "in_palette": bool(in_palette),
                "dpgf": _finite(dpgf),
            }
        )
    if projection == "pgf_vd":
        pgf_by_key = {p["key"]: p["y"] for p in points}

    markers = []
    for row in rows:
        marker = marker_for_row(row, projection, pgf_by_key, focused)
        if marker is not None:
            markers.append(marker)

    normal_line = None
    if projection == "pgf_vd":
        xs = [p["x"] for p in points] or [20.0, 100.0]
        x0, x1 = min(xs), max(xs)
        normal_line = [
            [x0, NORMAL_LINE_INTERCEPT + NORMAL_LINE_SLOPE * x0],
            [x1, NORMAL_LINE_INTERCEPT + NORMAL_LINE_SLOPE * x1],
        ]
    return {
        "projection": projection,
        "points": points,
        "markers": markers,
        "axes": {k: dict(v) for k, v in _AXES[projection].items()},
        "normal_line": normal_line,
    }


def marker_for_row(
    row: DesignGlassRow,
    projection: str,
    pgf_by_key: dict[str, float] | None = None,
    focused: int | None = None,
) -> dict | None:
    """Return the design marker of a row, or None when it has none.

    Mirrors, air and ideal indices have no marker, and neither has a glass
    without nd and Vd.
    """
    ref = row.ref
    if ref.kind not in (GlassKind.CATALOG, GlassKind.USER, GlassKind.MODEL):
        return None
    nd, vd = _finite(ref.nd), _finite(ref.vd)
    if nd is None or vd is None:
        return None
    if projection == "nd_vd":
        y = nd
    else:
        y = (pgf_by_key or {}).get(ref.key)
        if y is None:
            y = NORMAL_LINE_INTERCEPT + NORMAL_LINE_SLOPE * vd + (ref.dpgf or 0.0)
    return {
        "surface": row.surface,
        "x": vd,
        "y": y,
        "kind": "model" if ref.kind is GlassKind.MODEL else ref.kind.value,
        "key": ref.key if ref.kind is not GlassKind.MODEL else None,
        "focused": row.surface == focused,
    }
