"""Geometry configuration for changing the type of a surface.

This module is pure logic (no Qt). When a surface changes type, the new
geometry must start from something usable: the vertex radius and conic of the
old geometry, any coefficients that mean the same thing in the new type, and
sensible, all-zero default terms otherwise. A polynomial-type surface created
with no terms would show nothing to edit or free, so every such type is seeded
with a small set of terms here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Callable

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
#: Semi-diameter assumed when the surface has none yet.
FALLBACK_SEMI_DIAMETER = 10.0

#: Surface types that force a particular interaction model.
FORCED_INTERACTION = {"paraxial": "thin_lens", "grating": "diffractive"}
DEFAULT_INTERACTION = "refractive_reflective"


class SurfaceTypeError(ValueError):
    """A surface type change was refused; the message is meant for the user."""


def q2d_term_keys(count: int) -> list[tuple[str, int, int]]:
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


def q2d_order(key: tuple[str, int, int]) -> tuple[int, int, int]:
    """Sort key placing Q-2D terms in canonical order."""
    kind, m, n = key
    return (n, m, 0 if kind == "a" else 1)


def _float(value: Any, default: float) -> float:
    try:
        array = be.to_numpy(value)
        return float(array.reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return default


def vertex_radius_and_conic(geometry: Any) -> tuple[float, float]:
    """Read the vertex radius and conic that a geometry carries.

    Args:
        geometry: Any optiland geometry.

    Returns:
        ``(radius, conic)``; a plane has an infinite radius.
    """
    inf = float("inf")
    for name in ("radius", "R_yz", "Ry"):
        if hasattr(geometry, name):
            radius = _float(getattr(geometry, name), inf)
            break
    else:
        radius = inf
    for name in ("k", "k_yz", "ky"):
        if hasattr(geometry, name):
            conic = _float(getattr(geometry, name), 0.0)
            break
    else:
        conic = 0.0
    return radius, conic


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
        "freeform_coeffs": dict.fromkeys(q2d_term_keys(FORBES_Q2D_TERMS), 0.0),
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


_SEED_BUILDERS: dict[str, Callable[[_Seed], dict[str, Any]]] = {
    "even_asphere": _even_asphere_kwargs,
    "odd_asphere": _odd_asphere_kwargs,
    "polynomial": _polynomial_kwargs,
    "chebyshev": _polynomial_kwargs,
    "zernike": _zernike_kwargs,
    "toroidal": _toroidal_kwargs,
    "biconic": _biconic_kwargs,
    "forbes_qbfs": _forbes_qbfs_kwargs,
    "forbes_q2d": _forbes_q2d_kwargs,
    "grating": _grating_kwargs,
    "grid_sag": _grid_sag_kwargs,
    "nurbs": _nurbs_kwargs,
}


def geometry_kwargs(
    new_type: str, old_geometry: Any, semi_diameter: float | None
) -> dict[str, Any]:
    """Build the ``GeometryFactory`` keyword arguments for a type change.

    Args:
        new_type: Target surface type key.
        old_geometry: Geometry of the surface before the change.
        semi_diameter: Semi-diameter of the surface, if known.

    Returns:
        Keyword arguments for ``GeometryFactory.create``. Unknown (plugin)
        types get just the radius and conic.
    """
    radius, conic = vertex_radius_and_conic(old_geometry)
    half = semi_diameter if semi_diameter and semi_diameter > 0 else None
    half = half if half is not None else FALLBACK_SEMI_DIAMETER
    seed = _Seed(radius, conic, half, old_geometry)
    builder = _SEED_BUILDERS.get(new_type)
    return seed.base if builder is None else builder(seed)


def interaction_for(new_type: str, current: str) -> str | None:
    """Decide whether the interaction model must change with the surface type.

    Args:
        new_type: Target surface type key.
        current: ``interaction_type`` of the surface's present model.

    Returns:
        The interaction type to switch to, or ``None`` to keep the model.
    """
    forced = FORCED_INTERACTION.get(new_type)
    if forced is not None:
        return None if current == forced else forced
    if current in FORCED_INTERACTION.values():
        return DEFAULT_INTERACTION
    return None


_GEOMETRY_TYPES = {
    "EvenAsphere": "even_asphere",
    "OddAsphere": "odd_asphere",
    "PolynomialGeometry": "polynomial",
    "ChebyshevPolynomialGeometry": "chebyshev",
    "ZernikePolynomialGeometry": "zernike",
    "ToroidalGeometry": "toroidal",
    "BiconicGeometry": "biconic",
    "ForbesQNormalSlopeGeometry": "forbes_qbfs",
    "ForbesQ2dGeometry": "forbes_q2d",
    "GridSagGeometry": "grid_sag",
    "NurbsGeometry": "nurbs",
    "PlaneGrating": "grating",
    "StandardGratingGeometry": "grating",
}


def infer_surface_type(surface: Any) -> str | None:
    """Infer the type key of a surface whose ``surface_type`` was lost.

    The type is not part of the serialized surface, so an undo, a redo or a
    loaded file brings every surface back with ``surface_type=None``.

    Args:
        surface: An optiland surface.

    Returns:
        The type key, or ``None`` for an ordinary standard/plane surface.
    """
    model = getattr(surface, "interaction_model", None)
    if getattr(model, "interaction_type", "") == "thin_lens":
        return "paraxial"
    return _GEOMETRY_TYPES.get(type(surface.geometry).__name__)


def ensure_surface_type(surface: Any) -> None:
    """Fill in a missing ``surface_type`` from the geometry and interaction."""
    if getattr(surface, "surface_type", None) is None:
        inferred = infer_surface_type(surface)
        if inferred is not None:
            surface.surface_type = inferred
