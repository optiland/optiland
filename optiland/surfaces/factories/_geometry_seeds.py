"""Start values for a surface that changes its type.

The new geometry must start from something usable: the vertex radius and conic
of the old geometry, any coefficients that mean the same thing in the new type,
and all-zero default terms otherwise, so that there is something to edit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import optiland.backend as be

#: Number of ``r^2 ... r^2N`` terms seeded on an even asphere.
EVEN_ASPHERE_TERMS = 5
#: Number of ``r^1 ... r^N`` terms seeded on an odd asphere.
ODD_ASPHERE_TERMS = 5
#: Edge length of the square coefficient grid of polynomial surfaces.
POLYNOMIAL_ORDERS = 3
#: Number of Zernike terms seeded on a Zernike surface.
ZERNIKE_TERMS = 9
#: Number of Forbes Q-bfs radial terms seeded.
FORBES_QBFS_TERMS = 4
#: Number of Forbes Q-2D terms seeded.
FORBES_Q2D_TERMS = 9
#: Samples per axis of a seeded grid-sag surface.
GRID_SAG_SAMPLES = 5
#: Control points per axis of a seeded NURBS surface.
NURBS_POINTS = 5
#: Default grating period in µm (100 lines/mm).
GRATING_PERIOD = 10.0
#: Default focal length of an Abbe lens in mm.
ABBE_FOCAL_LENGTH = 100.0


def _q2d_term_keys(count: int) -> list[tuple[str, int, int]]:
    """Return the first *count* Forbes Q-2D term keys in canonical order.

    Terms are ordered by radial order ``n``, then azimuthal frequency ``m``;
    every ``m > 0`` has a cosine (``"a"``) and a sine (``"b"``) term. Keys
    follow the Zemax convention ``(kind, m, n)``.

    Args:
        count: How many keys to return.

    Returns:
        The keys, ``count`` long.
    """
    keys: list[tuple[str, int, int]] = []
    n = 0
    while len(keys) < count:
        for m in range(n + 1):
            keys.append(("a", m, n))
            if m > 0:
                keys.append(("b", m, n))
        n += 1
    return keys[:count]


def _float(value: Any, default: float) -> float:
    try:
        array = be.to_numpy(value)
        return float(array.reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return default


def _zeros_2d(size: int) -> list[list[float]]:
    return [[0.0] * size for _ in range(size)]


def _compatible_2d(geometry: Any) -> list[list[float]] | None:
    """Return the coefficient grid of a polynomial/Chebyshev geometry."""
    if type(geometry).__name__ not in (
        "PolynomialGeometry",
        "ChebyshevPolynomialGeometry",
    ):
        return None
    array = be.to_numpy(be.atleast_2d(geometry.coefficients))
    if array.size == 0:
        return None
    return [[float(v) for v in row] for row in array]


@dataclass(frozen=True)
class _Seed:
    """Vertex data every geometry seed starts from.

    Attributes:
        radius: Vertex radius of the old geometry.
        conic: Vertex conic of the old geometry.
        half: Semi-diameter used to scale grid and NURBS seeds.
        old: The geometry before the type change.
    """

    radius: float
    conic: float
    half: float
    old: Any

    @property
    def base(self) -> dict[str, Any]:
        """Radius and conic keyword arguments."""
        return {"radius": self.radius, "conic": self.conic}


def _even_asphere_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed an even asphere with zero terms."""
    return {**seed.base, "coefficients": [0.0] * EVEN_ASPHERE_TERMS}


def _odd_asphere_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed an odd asphere with zero terms."""
    return {**seed.base, "coefficients": [0.0] * ODD_ASPHERE_TERMS}


def _polynomial_kwargs(seed: _Seed) -> dict[str, Any]:
    """Keep a compatible coefficient grid, else seed zeros."""
    grid = _compatible_2d(seed.old) or _zeros_2d(POLYNOMIAL_ORDERS)
    return {**seed.base, "coefficients": grid}


def _zernike_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed a Zernike surface with zero terms."""
    return {**seed.base, "coefficients": [0.0] * ZERNIKE_TERMS}


def _toroidal_kwargs(seed: _Seed) -> dict[str, Any]:
    """Carry over toroidal radii and Y coefficients where they exist."""
    if not hasattr(seed.old, "R_rot"):
        return {"radius_x": seed.radius, "radius_y": seed.radius, "conic": seed.conic}
    return {
        "radius_x": _float(seed.old.R_rot, seed.radius),
        "radius_y": seed.radius,
        "conic": seed.conic,
        "toroidal_coeffs_poly_y": [
            float(v) for v in be.to_numpy(be.atleast_1d(seed.old.coeffs_poly_y))
        ],
    }


def _biconic_kwargs(seed: _Seed) -> dict[str, Any]:
    """Carry over biconic radii and conics where they exist."""
    old = seed.old
    if not hasattr(old, "Rx"):
        return {
            "radius_x": seed.radius,
            "radius_y": seed.radius,
            "conic_x": seed.conic,
            "conic_y": seed.conic,
        }
    return {
        "radius_x": _float(old.Rx, seed.radius),
        "radius_y": _float(old.Ry, seed.radius),
        "conic_x": _float(old.kx, 0.0),
        "conic_y": _float(old.ky, 0.0),
    }


def _forbes_qbfs_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed a Forbes Q-bfs surface with zero terms."""
    return {
        **seed.base,
        "radial_terms": dict.fromkeys(range(FORBES_QBFS_TERMS), 0.0),
        "norm_radius": None,
    }


def _forbes_q2d_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed a Forbes Q-2D surface with zero terms."""
    return {
        **seed.base,
        "freeform_coeffs": dict.fromkeys(_q2d_term_keys(FORBES_Q2D_TERMS), 0.0),
        "norm_radius": None,
    }


def _grating_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed a grating with the default order, period and angle."""
    return {
        **seed.base,
        "grating_order": 1,
        "grating_period": GRATING_PERIOD,
        "groove_orientation_angle": 0.0,
    }


def _grid_sag_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed a flat grid-sag surface spanning the semi-diameter."""
    axis = [
        float(v)
        for v in be.to_numpy(
            be.linspace(-seed.half, seed.half, GRID_SAG_SAMPLES)
        ).tolist()
    ]
    return {
        "x_coordinates": axis,
        "y_coordinates": axis,
        "sag_values": _zeros_2d(GRID_SAG_SAMPLES),
    }


def _nurbs_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed a NURBS surface normalized to the semi-diameter."""
    return {
        **seed.base,
        "nurbs_norm_x": seed.half,
        "nurbs_norm_y": seed.half,
        "n_points_u": NURBS_POINTS,
        "n_points_v": NURBS_POINTS,
    }


def _paraxial_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed a thin lens without power."""
    return {**seed.base, "f": float("inf")}


def _abbe_lens_kwargs(seed: _Seed) -> dict[str, Any]:
    """Seed an Abbe lens; its focal length must be finite."""
    return {**seed.base, "f": ABBE_FOCAL_LENGTH}
