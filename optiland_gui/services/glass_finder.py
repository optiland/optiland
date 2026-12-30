"""Pair/triplet glass finder and "Make real" for the Materials workspace.

Pure numpy (GUI service; the numpy backend is fine here). The finder picks
glasses for two or three glass elements, at any positions, so that the group
keeps its power contribution, zeroes the axial colour of the system and, for
three elements, also zeroes the secondary spectrum. All elements are treated as
thin lenses in air, evaluated at the primary wavelength for power and at the
d/F/C/g lines for dispersion.

Notation, for element ``k`` with marginal ray height ``y_k``, thin-lens power
``phi_k``, Abbe number ``V_k`` and relative partial dispersion ``P_k`` (PgF)::

    sum_k y_k phi_k         = sum_k y_k phi_k0              (group power)
    sum_k y_k^2 phi_k / V_k = -C_rest                       (axial colour)
    sum_k y_k^2 phi_k P_k / V_k = -S_rest                   (secondary, 3 only)

``C_rest`` and ``S_rest`` are the same sums over every other glass element.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .job_records import check_cancelled
from .materials_model import (
    WAVELENGTH_C,
    WAVELENGTH_D,
    WAVELENGTH_F,
    FinderCandidate,
    FinderRequest,
    GlassKind,
    GlassRef,
    Palette,
)

logger = logging.getLogger(__name__)

#: g line (mercury), in micrometres; defines PgF.
WAVELENGTH_G = 0.4358343
#: Triplet prefilter size (documented heuristic, see ``prefilter_extremes``).
TRIPLET_PREFILTER = 120
#: A solution is discarded when any ``|phi_k|`` exceeds this times ``|Phi_group|``.
MAX_POWER_RATIO = 4.0
#: Pair search is chunked so temporaries stay small on the laptop.
_PAIR_CHUNK = 128
_TRIPLET_CHUNK = 8
#: Relative determinant below which a glass combination is singular.
_SINGULAR = 1e-9

#: "Make real" distance scales: one unit of weighted distance is a difference of
#: 0.01 in nd, 2.0 in Vd or 0.002 in dPgF (roughly a catalog-neighbour spacing).
NEAREST_SCALE_ND = 0.01
NEAREST_SCALE_VD = 2.0
NEAREST_SCALE_DPGF = 0.002


@dataclass(frozen=True)
class GlassLayer:
    """One glass layer of the active optic, as a thin lens in air.

    Attributes:
        surface: First surface of the layer.
        y: Marginal ray height at the first surface.
        power: Thin-lens power ``(n - 1)(c1 - c2)`` at the primary wavelength.
        v: Abbe number, or None when the material has no dispersion.
        p: Relative partial dispersion PgF, or None.
    """

    surface: int
    y: float
    power: float
    v: float | None
    p: float | None


def _index(material: Any, wavelength: float) -> float:
    """Return a scalar refractive index of ``material``."""
    value = material.n(wavelength)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return float(np.asarray(value, dtype=float).reshape(-1)[0])


def _dispersion(material: Any) -> tuple[float | None, float | None]:
    """Return ``(V, PgF)`` of a material, or ``(None, None)`` if non-dispersive."""
    try:
        nd = _index(material, WAVELENGTH_D)
        nf = _index(material, WAVELENGTH_F)
        nc = _index(material, WAVELENGTH_C)
        ng = _index(material, WAVELENGTH_G)
    except Exception:
        logger.debug("No dispersion for a glass.", exc_info=True)
        return None, None
    span = nf - nc
    if not math.isfinite(span) or abs(span) < 1e-12:
        return None, None
    return (nd - 1.0) / span, (ng - nf) / span


def glass_layers(optic: Any) -> list[GlassLayer]:
    """Return every refractive glass layer of ``optic`` as a thin lens.

    A layer is the glass after surface ``s`` and before surface ``s + 1``; its
    power is ``(n - 1)(c_s - c_{s+1})`` (thin lens in air). The powers of the
    layers of a cemented group sum to the group's thin power, so the same
    convention serves cemented and air-spaced elements. Mirror surfaces and
    non-glass media (``n`` within 1e-6 of 1) end a layer.

    Args:
        optic: The optical system (numpy backend).

    Returns:
        Layers in surface order.
    """
    import optiland.backend as be

    surfaces = optic.surfaces.surfaces
    y_all = be.to_numpy(optic.paraxial.marginal_ray()[0]).reshape(-1)
    primary = float(optic.wavelengths.primary_wavelength.value)
    layers: list[GlassLayer] = []
    for index in range(1, len(surfaces) - 1):
        first, second = surfaces[index], surfaces[index + 1]
        material = first.material_post
        if getattr(first.interaction_model, "is_reflective", False):
            continue
        if getattr(second.interaction_model, "is_reflective", False):
            continue
        try:
            n = _index(material, primary)
            c1 = _curvature(first)
            c2 = _curvature(second)
        except Exception:
            logger.debug("Skipped a glass layer.", exc_info=True)
            continue
        if abs(n - 1.0) < 1e-6 or not math.isfinite(n):
            continue
        v, p = _dispersion(material)
        layers.append(
            GlassLayer(index, float(y_all[index]), (n - 1.0) * (c1 - c2), v, p)
        )
    return layers


def _curvature(surface: Any) -> float:
    """Return the paraxial curvature of a surface (0 for planes)."""
    radius = getattr(surface.geometry, "radius", None)
    if radius is None:
        return 0.0
    value = float(np.asarray(radius, dtype=float).reshape(-1)[0])
    if not math.isfinite(value) or value == 0.0:
        return 0.0
    return 1.0 / value


# ---------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------


def candidate_table(
    palette: Palette, table: Any | None = None
) -> tuple[Any, np.ndarray]:
    """Return palette glasses with nd, Vd and PgF present.

    Args:
        palette: Candidate glasses.
        table: A ``GlassTable``; loaded when None.

    Returns:
        ``(frame, array)`` where ``frame`` is the filtered pandas frame
        (index reset) and ``array`` is ``(n, 4)`` of nd, Vd, PgF, dPgF.
    """
    if table is None:
        from optiland.materials import GlassTable

        table = GlassTable.load()
    frame = table.frame
    keep = frame[["nd", "vd", "pgf", "dpgf"]].notna().all(axis=1) & (frame["vd"] > 0)
    keep &= np.array(
        [
            palette.contains(str(name), str(catalog))
            for name, catalog in zip(frame["name"], frame["catalog"], strict=True)
        ],
        dtype=bool,
    )
    frame = frame[keep].reset_index(drop=True)
    return frame, frame[["nd", "vd", "pgf", "dpgf"]].to_numpy(dtype=float)


def prefilter_extremes(
    values: np.ndarray, count: int = TRIPLET_PREFILTER
) -> np.ndarray:
    """Pick ``count`` glasses spanning the Vd / dPgF extremes.

    Heuristic for the triplet search, which is cubic in the glass count:
    farthest-point sampling (maximin) in the plane of ``log Vd`` and ``dPgF``,
    both scaled to unit standard deviation and starting from the lowest-Vd
    glass. The hull of the dispersion plane (the glasses that make apochromats
    possible) is covered first and the interior fills in afterwards, so the
    set is deterministic and keeps both ends of the glass map.

    Args:
        values: ``(n, 4)`` array of nd, Vd, PgF, dPgF.
        count: Number of glasses to keep.

    Returns:
        Sorted indices into ``values``.
    """
    n = len(values)
    if n <= count:
        return np.arange(n)
    plane = np.column_stack([np.log(values[:, 1]), values[:, 3]])
    spread = plane.std(axis=0)
    plane = (plane - plane.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    chosen = [int(np.argmin(values[:, 1]))]
    distance = np.linalg.norm(plane - plane[chosen[0]], axis=1)
    while len(chosen) < count:
        nxt = int(np.argmax(distance))
        chosen.append(nxt)
        distance = np.minimum(distance, np.linalg.norm(plane - plane[nxt], axis=1))
    return np.sort(np.array(chosen))


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Problem:
    """Element data and constants of one finder run."""

    y: np.ndarray
    phi0: np.ndarray
    c_rest: float
    s_rest: float

    @property
    def target(self) -> float:
        """Required ``sum y_k phi_k``."""
        return float(np.dot(self.y, self.phi0))

    @property
    def phi_group(self) -> float:
        """Group power ``Phi``: ``sum y phi0`` divided by the mean height.

        Equals ``sum phi0`` when all heights are equal. For (near) zero mean
        height or an afocal group it falls back to ``sum |phi0|``.
        """
        mean_y = float(np.mean(self.y))
        scale = float(np.max(np.abs(self.y)))
        phi = self.target / mean_y if abs(mean_y) > 1e-9 * max(scale, 1e-300) else 0.0
        if abs(phi) < 1e-9 * float(np.sum(np.abs(self.phi0))):
            return float(np.sum(np.abs(self.phi0)))
        return phi


def solve_pairs(
    problem: _Problem, v: np.ndarray, p: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve the 2x2 system for all ordered glass pairs (Cramer's rule).

    Args:
        problem: Two-element problem.
        v: Abbe numbers of the candidates, shape ``(n,)``.
        p: PgF of the candidates, shape ``(n,)``.

    Returns:
        ``(i, j, phi, residual)``: glass indices for elements 1 and 2, powers
        ``(m, 2)`` and signed secondary residual ``(m,)`` for the pairs that
        pass the singular and power-ratio filters.
    """
    y1, y2 = float(problem.y[0]), float(problem.y[1])
    target, c_rest, s_rest = problem.target, problem.c_rest, problem.s_rest
    limit = MAX_POWER_RATIO * abs(problem.phi_group)
    k = y1 * y1 / v  # colour weight of element 1 per unit power
    m = y2 * y2 / v
    out_i, out_j, out_phi, out_res = [], [], [], []
    n = len(v)
    for start in range(0, n, _PAIR_CHUNK):
        a = np.arange(start, min(start + _PAIR_CHUNK, n))
        ka, pa = k[a][:, None], p[a][:, None]
        det = y1 * m[None, :] - y2 * ka
        ok = np.abs(det) > _SINGULAR * (abs(y1) * m[None, :] + abs(y2) * np.abs(ka))
        det = np.where(ok, det, 1.0)
        phi1 = (target * m[None, :] + y2 * c_rest) / det
        phi2 = (-c_rest * y1 - ka * target) / det
        ok &= (np.abs(phi1) <= limit) & (np.abs(phi2) <= limit)
        ok &= a[:, None] != np.arange(n)[None, :]
        residual = ka * pa * phi1 + (m * p)[None, :] * phi2 + s_rest
        ia, ib = np.nonzero(ok)
        out_i.append(a[ia])
        out_j.append(ib)
        out_phi.append(np.column_stack([phi1[ia, ib], phi2[ia, ib]]))
        out_res.append(residual[ia, ib])
    return (
        np.concatenate(out_i),
        np.concatenate(out_j),
        np.concatenate(out_phi) if out_phi else np.empty((0, 2)),
        np.concatenate(out_res),
    )


def solve_triplets(
    problem: _Problem, v: np.ndarray, p: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the 3x3 system for all ordered glass triplets (Cramer's rule).

    Args:
        problem: Three-element problem.
        v: Abbe numbers of the candidates, shape ``(n,)``.
        p: PgF of the candidates, shape ``(n,)``.

    Returns:
        ``(index, phi, residual)``: glass indices ``(m, 3)``, powers ``(m, 3)``
        and the secondary residual ``(m,)`` of the solutions that pass the
        singular and power-ratio filters. The residual is zero by construction
        and is reported as a numerical check.
    """
    y = problem.y
    rhs = np.array([problem.target, -problem.c_rest, -problem.s_rest])
    limit = MAX_POWER_RATIO * abs(problem.phi_group)
    n = len(v)
    # Columns of the system matrix per glass: (y, y^2/V, y^2 P/V) for each element.
    cols = [
        np.stack([np.full(n, y[e]), y[e] ** 2 / v, y[e] ** 2 * p / v], axis=-1)
        for e in range(3)
    ]  # each (n, 3): column of element e for glass g
    idx_all, phi_all, res_all = [], [], []
    ar = np.arange(n)
    for start in range(0, n, _TRIPLET_CHUNK):
        a = np.arange(start, min(start + _TRIPLET_CHUNK, n))
        # Matrix columns, shape (len(a), n, n, 3 rows).
        c1 = cols[0][a][:, None, None, :]
        c2 = cols[1][None, :, None, :]
        c3 = cols[2][None, None, :, :]
        c1, c2, c3 = np.broadcast_arrays(c1, c2, c3)
        mat = np.stack([c1, c2, c3], axis=-1)  # (a, n, n, 3, 3), columns = elements
        det = np.linalg.det(mat)
        scale = (
            np.abs(c1).max(axis=-1) * np.abs(c2).max(axis=-1) * np.abs(c3).max(axis=-1)
        )
        ok = np.abs(det) > _SINGULAR * scale
        ok &= (a[:, None, None] != ar[None, :, None]) & (
            a[:, None, None] != ar[None, None, :]
        )
        ok &= ar[None, :, None] != ar[None, None, :]
        ia, ib, ic = np.nonzero(ok)
        if len(ia) == 0:
            continue
        sol = np.linalg.solve(
            mat[ia, ib, ic], np.broadcast_to(rhs[:, None], (len(ia), 3, 1))
        )[..., 0]
        keep = np.abs(sol).max(axis=1) <= limit
        ia, ib, ic, sol = ia[keep], ib[keep], ic[keep], sol[keep]
        glass = np.column_stack([a[ia], ib, ic])
        resid = (
            np.einsum(
                "me,me->m",
                sol,
                np.stack(
                    [
                        cols[0][glass[:, 0], 2],
                        cols[1][glass[:, 1], 2],
                        cols[2][glass[:, 2], 2],
                    ],
                    axis=1,
                ),
            )
            + problem.s_rest
        )
        idx_all.append(glass)
        phi_all.append(sol)
        res_all.append(resid)
    if not idx_all:
        return np.empty((0, 3), int), np.empty((0, 3)), np.empty(0)
    return (
        np.concatenate(idx_all),
        np.concatenate(phi_all),
        np.concatenate(res_all),
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _build_problem(optic: Any, surfaces: tuple[int, ...]) -> _Problem:
    """Gather element heights, powers and the rest-of-system sums."""
    layers = {layer.surface: layer for layer in glass_layers(optic)}
    missing = [s for s in surfaces if s not in layers]
    if missing or len(set(surfaces)) != len(surfaces):
        raise ValueError(f"Surfaces {surfaces} are not distinct glass elements.")
    selected = [layers[s] for s in surfaces]
    c_rest = s_rest = 0.0
    for surface, layer in layers.items():
        if surface in surfaces or layer.v is None or layer.p is None:
            continue
        weight = layer.y**2 * layer.power / layer.v
        c_rest += weight
        s_rest += weight * layer.p
    return _Problem(
        y=np.array([layer.y for layer in selected]),
        phi0=np.array([layer.power for layer in selected]),
        c_rest=c_rest,
        s_rest=s_rest,
    )


def _ref(frame: Any, row: int) -> GlassRef:
    """Return the catalog ``GlassRef`` of a candidate row."""
    r = frame.iloc[row]
    return GlassRef(
        GlassKind.CATALOG,
        str(r["name"]),
        str(r["catalog"]),
        nd=float(r["nd"]),
        vd=float(r["vd"]),
        dpgf=float(r["dpgf"]),
    )


def run_finder(
    optic: Any, request: FinderRequest, table: Any | None = None
) -> list[FinderCandidate]:
    """Find glass pairs or triplets for the selected elements.

    Two elements: solve power and axial colour, rank by ``|secondary residual|``
    (then by power ratio). Three elements: also zero the secondary spectrum,
    rank by ``max |phi_k| / |Phi|`` then ``|residual|``. Solutions with any
    ``|phi_k| > 4 |Phi|`` are discarded.

    Args:
        optic: Optical system in the configuration named by ``request.config``.
        request: Selected elements (first surface of each), palette, ``top_k``.
        table: A ``GlassTable``; loaded when None.

    Returns:
        Up to ``top_k`` candidates, best first; ``preview`` is None.

    Raises:
        ValueError: If the selection is not 2 or 3 distinct glass elements.
    """
    surfaces = tuple(int(s) for s in request.surfaces)
    if len(surfaces) not in (2, 3):
        raise ValueError("The finder needs two or three elements.")
    problem = _build_problem(optic, surfaces)
    if float(np.sum(np.abs(problem.phi0))) == 0.0:
        return []
    frame, values = candidate_table(request.palette, table)
    if len(values) < 2:
        return []
    top_k = max(1, int(request.top_k))
    ratio_scale = abs(problem.phi_group)

    if len(surfaces) == 2:
        i, j, phi, resid = solve_pairs(problem, values[:, 1], values[:, 2])
        if len(i) == 0:
            return []
        ratio = np.abs(phi).max(axis=1) / ratio_scale
        order = np.lexsort((ratio, np.abs(resid)))[:top_k]
        picks = [((int(i[o]), int(j[o])), phi[o], resid[o], ratio[o]) for o in order]
    else:
        keep = prefilter_extremes(values)
        sub = values[keep]
        idx, phi, resid = solve_triplets(problem, sub[:, 1], sub[:, 2])
        if len(idx) == 0:
            return []
        ratio = np.abs(phi).max(axis=1) / ratio_scale
        order = np.lexsort((np.abs(resid), ratio))[:top_k]
        picks = [
            (tuple(int(keep[g]) for g in idx[o]), phi[o], resid[o], ratio[o])
            for o in order
        ]
    return [
        FinderCandidate(
            refs=tuple(_ref(frame, g) for g in glasses),
            powers=tuple(float(x) for x in powers),
            secondary_residual=float(res),
            power_ratio_max=float(rat),
            preview=None,
        )
        for glasses, powers, res, rat in picks
    ]


def prepare_finder(snapshot: Any, parameters: dict, progress: Any, cancelled: Any):
    """Worker entry: run the finder on a restored optic, off the main thread.

    Args:
        snapshot: ``PreparedOptic`` snapshot of the design.
        parameters: ``{"request": FinderRequest}``.
        progress: Progress callback ``progress(text, done, total)``.
        cancelled: Event-like object with ``is_set()``.

    Returns:
        ``{"candidates": list[FinderCandidate]}``.
    """
    check_cancelled(cancelled)
    progress("Preparing finder", 0, 3)
    optic = snapshot.restore()
    optic.updater.update()
    check_cancelled(cancelled)
    progress("Solving glass combinations", 1, 3)
    candidates = run_finder(optic, parameters["request"], parameters.get("table"))
    check_cancelled(cancelled)
    progress(f"Found {len(candidates)} candidates", 3, 3)
    return {"candidates": candidates}


def apply_target_powers(candidate: FinderCandidate, surfaces: tuple[int, ...]):
    """Return target element powers for a candidate, for W5's ``powers=``.

    Args:
        candidate: A finder result.
        surfaces: The request's first surface of each element, same order.

    Returns:
        ``tuple[(surface, power), ...]`` matching ``PreviewRequest.powers``.
    """
    return tuple(
        (int(s), float(p)) for s, p in zip(surfaces, candidate.powers, strict=True)
    )


def nearest_real(
    nd: float,
    vd: float,
    dpgf: float | None,
    palette: Palette,
    table: Any | None = None,
    k: int = 8,
) -> list[GlassRef]:
    """Return the ``k`` palette glasses nearest a model glass ("Make real").

    Distance is Euclidean in ``(nd / 0.01, Vd / 2, dPgF / 0.002)``
    (``NEAREST_SCALE_*``). The dPgF term is dropped when ``dpgf`` is None.
    Ties break by palette catalog order, then name.

    Args:
        nd: Model index at the d line.
        vd: Model Abbe number.
        dpgf: Model dPgF, or None to ignore it.
        palette: Candidate glasses.
        table: A ``GlassTable``; loaded when None.
        k: Number of glasses to return.

    Returns:
        Glass references, nearest first.
    """
    if table is None:
        from optiland.materials import GlassTable

        table = GlassTable.load()
    frame = table.frame
    cols = ["nd", "vd"] + (["dpgf"] if dpgf is not None else [])
    keep = frame[cols].notna().all(axis=1)
    keep &= np.array(
        [
            palette.contains(str(n), str(c))
            for n, c in zip(frame["name"], frame["catalog"], strict=True)
        ],
        dtype=bool,
    )
    frame = frame[keep].reset_index(drop=True)
    if frame.empty:
        return []
    dist2 = ((frame["nd"].to_numpy(float) - nd) / NEAREST_SCALE_ND) ** 2 + (
        (frame["vd"].to_numpy(float) - vd) / NEAREST_SCALE_VD
    ) ** 2
    if dpgf is not None:
        dist2 = (
            dist2 + ((frame["dpgf"].to_numpy(float) - dpgf) / NEAREST_SCALE_DPGF) ** 2
        )
    rank = np.array([palette.catalog_rank(str(c)) for c in frame["catalog"]])
    names = frame["name"].astype(str).to_numpy()
    order = np.lexsort((names, rank, np.round(dist2, 12)))[: max(0, k)]
    refs = []
    for o in order:
        r = frame.iloc[int(o)]
        value = r["dpgf"]
        refs.append(
            GlassRef(
                GlassKind.CATALOG,
                str(r["name"]),
                str(r["catalog"]),
                nd=float(r["nd"]),
                vd=float(r["vd"]),
                dpgf=None if value != value else float(value),
            )
        )
    return refs
