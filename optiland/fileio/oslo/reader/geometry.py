"""Documented OSLO surface equations mapped to existing Optiland geometries."""

from __future__ import annotations

import math
import re
from typing import Any


def _general_coefficients(data: dict[str, Any]) -> dict[int, Any]:
    """Collect the ``ASn`` general asphere coefficients, checking the index limit."""
    general = {int(k[2:]): v for k, v in data.items() if re.fullmatch(r"AS\d+", k)}
    if general and max(general) > 256:
        raise ValueError("OSLO asphere coefficient index exceeds supported limit 256")
    return general


def _xy_polynomial_params(general: dict[int, Any], scale: float) -> dict[str, Any]:
    """Map ``ASX`` coefficients onto an XY polynomial surface."""
    order = int((math.sqrt(8 * max(general, default=0) + 1) - 1) // 2)
    coefficients = [[0.0] * (order + 1) for _ in range(order + 1)]
    for i, value in general.items():
        degree = int((math.sqrt(8 * i + 1) - 1) // 2)
        y_power = i - degree * (degree + 1) // 2
        coefficients[degree - y_power][y_power] = value * scale ** (1 - degree)
    return {"surface_type": "polynomial", "coefficients": coefficients}


def _radial_asphere_params(
    kind: str, general: dict[int, Any], scale: float
) -> dict[str, Any]:
    """Map ``ASR`` (even) or ``ARA`` (odd) coefficients onto a radial asphere."""
    if general.get(0, 0.0):
        raise ValueError(f"OSLO {kind} with nonzero AS0 requires an offset sag")
    step = 2 if kind == "ASR" else 1
    coefficients = [
        general.get(i, 0.0) * scale ** (1 - step * i)
        for i in range(1, max(general, default=1) + 1)
    ]
    return {
        "surface_type": "even_asphere" if step == 2 else "odd_asphere",
        "coefficients": coefficients,
    }


def _even_asphere_params(data: dict[str, Any], scale: float) -> dict[str, Any]:
    """Map the ``AD``/``AE``/``AF``/``AG`` terms onto an even asphere."""
    coefficients = [0.0] + [
        data.get(k, 0.0) * scale ** (1 - power)
        for k, power in zip(("AD", "AE", "AF", "AG"), (4, 6, 8, 10), strict=True)
    ]
    return {"surface_type": "even_asphere", "coefficients": coefficients}


def surface_geometry(data: dict[str, Any], scale: float) -> dict[str, Any]:
    """Return surface kwargs in millimeters (Program Reference pp. 70–74)."""
    radius = data.get("RD", math.inf) or math.inf
    params = {
        "surface_type": "standard",
        "radius": radius * scale,
        "conic": data.get("CC", 0.0),
    }
    kind = data.get("ASP", "ADO")
    general = _general_coefficients(data)
    if kind == "ASX":
        params.update(_xy_polynomial_params(general, scale))
    elif kind in {"ASR", "ARA"}:
        params.update(_radial_asphere_params(kind, general, scale))
    elif any(k in data for k in ("AD", "AE", "AF", "AG")):
        params.update(_even_asphere_params(data, scale))
    if "CVX" in data:
        if kind not in {"ADO", "ASR"}:
            raise ValueError("OSLO toric requires an even YZ asphere profile")
        cvx = data["CVX"]
        params.update(
            surface_type="toroidal",
            radius_y=params.pop("radius"),
            radius_x=scale / cvx if cvx else math.inf,
            toroidal_coeffs_poly_y=params.pop("coefficients", []),
        )
    return params
