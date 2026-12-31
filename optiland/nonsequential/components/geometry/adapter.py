"""Adapter that lets any sequential geometry act as an NSQ component geometry.

:class:`SequentialGeometryAdapter` wraps an ``optiland.geometries`` geometry
(Zernike, polynomial, Chebyshev, B-spline sag, grid sag, aspheres, ...) and
exposes it through the :class:`~.base.ComponentGeometry` interface, so a
freeform face can be traced by the non-sequential engines.

Kramer Harrison, 2026
"""

from __future__ import annotations

import copy
import inspect
import math
from typing import Any

import numpy as np

import optiland.backend as be
from optiland.nonsequential._utils import as_float, as_param, is_tensor
from optiland.nonsequential.components.geometry.base import AABB, ComponentGeometry
from optiland.rays.real_rays import RealRays

# Denominators below this magnitude are not divided by.
_TINY = 1e-30

# Samples per axis used to bound the sag over the aperture disk, and the
# relative padding added to the sampled sag range.
_BBOX_GRID = 65
_BBOX_PAD = 0.02

# Relative padding of the sag slab that decides which rays can reach the face.
_SLAB_PAD = 0.05

# The accept threshold is at least this many times the solver tolerance.
_ROOT_TOL_FACTOR = 10.0

# Points on the aperture ring used to average the rim sag.
_RIM_SAMPLES = 64


def _slice_rays(rays: RealRays, sl: slice) -> RealRays:
    """Return the rays ``sl`` as a new bundle (views of the same arrays)."""
    return RealRays(
        rays.x[sl], rays.y[sl], rays.z[sl], rays.L[sl], rays.M[sl], rays.N[sl],
        rays.i[sl], rays.w[sl],
    )  # fmt: skip


def _scatter(values: Any, mask: Any, like: Any) -> Any:
    """Return an array shaped like ``like``: NaN, with ``values`` at ``mask``.

    Differentiable on Torch (``masked_scatter`` records the operation).
    """
    base = be.full_like(like, be.nan)
    if be.get_backend() == "torch":
        import torch  # noqa: PLC0415

        return base.masked_scatter(torch.as_tensor(mask, device=base.device), values)
    out = base.copy()
    out[mask] = values
    return out


def _detach_object(obj: Any, memo: dict[int, Any]) -> Any:
    """Return a shallow copy of ``obj`` with all Torch tensors detached."""
    obj_id = id(obj)
    if obj_id in memo:
        return memo[obj_id]
    out = copy.copy(obj)
    memo[obj_id] = out
    for name, value in vars(out).items():
        if name == "cs":
            continue
        if name in ("_watched", "_watched_state"):
            setattr(out, name, ())
            continue
        setattr(out, name, _detach_value(value, memo))
    return out


def _detach_value(value: Any, memo: dict[int, Any] | None = None) -> Any:
    """Return ``value`` with every Torch tensor replaced by NumPy data."""
    if is_tensor(value):
        arr = value.detach().cpu().numpy()
        return float(arr) if arr.ndim == 0 else arr
    if memo is None:
        memo = {}
    if isinstance(value, list | tuple):
        return type(value)(_detach_value(v, memo) for v in value)
    if isinstance(value, dict):
        return {k: _detach_value(v, memo) for k, v in value.items()}
    if (
        hasattr(value, "__dict__")
        and not isinstance(value, type)
        and type(value).__module__.startswith("optiland.")
    ):
        return _detach_object(value, memo)
    return value


class _DiskAperture:
    """Minimal aperture exposing ``contains(x, y)`` for the root seed.

    The sequential geometries use ``aperture.contains`` only to prefer, among
    the roots of the base conic, one that lands inside the used region.
    """

    def __init__(self, radius: Any) -> None:
        self.radius = radius

    def contains(self, x: Any, y: Any) -> Any:
        """Return True where ``(x, y)`` lies inside the disk."""
        return (x**2 + y**2) <= self.radius**2


class SequentialGeometryAdapter(ComponentGeometry):
    """A sequential ``optiland.geometries`` geometry as an NSQ geometry.

    The wrapped geometry is evaluated in the component's local frame, with its
    vertex at the local origin (the sequential geometry's own coordinate
    system is not applied: the NSQ component supplies the placement). The
    face is clipped to a circular aperture of radius ``aperture_radius``
    centred on the local z-axis.

    Both travel directions are handled: a ray may approach the face from the
    ``-z`` or the ``+z`` side, and the nearest root with ``t`` above the
    dtype-aware self-intersection threshold ``eps`` (see
    :mod:`optiland.nonsequential._tol`) is returned. The threshold is raised
    to ``10 * geometry.tol`` when that is larger, because an iterative solve
    only locates a root to its tolerance.

    Multi-root edge case:
        The intersection is found by the geometry's own ``distance`` method.
        For Newton-Raphson geometries this starts from the base-conic root in
        front of the ray and converges to the freeform root nearest that
        seed. A strongly curved freeform can cross a ray more than once, and
        a root nearer along the ray than the one found, or one on the other
        side of a fold, is not searched for. When the converged root is not
        beyond ``eps`` the ray counts as a miss; no second search is made.
        Rays whose iteration does not converge are misses too.

    Normals follow the NSQ contract of
    :meth:`ComponentGeometry.ray_intersect`: ``n_geom`` is fixed per surface
    point and points toward local ``+z`` (from the ``material_front`` side to
    the ``material_back`` side), exactly as for
    :class:`~optiland.nonsequential.components.geometry.analytic.conic.ConicGeometry`.
    The sequential geometries do not agree on the sign of their normals, so
    this class orients every normal toward ``+z``.

    Attributes:
        geometry: The wrapped sequential geometry.
        aperture_radius: Semi-aperture of the face [mm].
    """

    def __init__(self, geometry: Any, aperture_radius: float | None = None) -> None:
        """Initialize the adapter.

        Args:
            geometry: An ``optiland.geometries`` geometry with ``distance``
                and ``surface_normal`` methods.
            aperture_radius: Semi-aperture of the face [mm]. If None, the
                ``aperture_radius`` attribute of ``geometry`` is used.

        Raises:
            TypeError: If ``geometry`` lacks ``distance`` or ``surface_normal``.
            ValueError: If no aperture radius is given and ``geometry`` has
                none.
        """
        if not (
            hasattr(geometry, "distance")
            and hasattr(geometry, "surface_normal")
            and hasattr(geometry, "sag")
        ):
            raise TypeError(
                f"{type(geometry).__name__} is not a sequential geometry: it "
                "needs distance, surface_normal and sag methods."
            )
        if aperture_radius is None:
            aperture_radius = getattr(geometry, "aperture_radius", None)
        if aperture_radius is None:
            raise ValueError(
                "aperture_radius is required: the geometry carries no clear aperture."
            )
        self.geometry = geometry
        self.aperture_radius = as_param(aperture_radius)
        self._takes_aperture = (
            "aperture" in inspect.signature(geometry.distance).parameters
        )

    def detached(self) -> SequentialGeometryAdapter:
        """Return a copy that carries no Torch tensors.

        The wrapped geometry is shallow-copied with every tensor attribute
        replaced by NumPy data, so the copy can be evaluated on the NumPy
        backend while a differentiable scene is built (the volume checks do
        this). This adapter and its geometry are untouched.

        Returns:
            A new adapter around the detached geometry copy.
        """
        return SequentialGeometryAdapter(
            _detach_object(self.geometry, {}), as_float(self.aperture_radius)
        )

    # ------------------------------------------------------------------
    # intersection
    # ------------------------------------------------------------------

    def _accept_floor(self, eps: float | np.ndarray | None) -> Any:
        """Raise the self-intersection threshold to the solver's root accuracy.

        A Newton solve stops when its residual is below the geometry's ``tol``,
        so a ray that starts on the face finds that same point again at
        ``t`` of the order of ``tol``, above the few-ulp threshold that is
        right for the closed-form conics. Accepting it would bounce the ray
        off the face until the depth cap. The threshold is therefore at least
        ``10 * tol``.

        Args:
            eps: The caller's threshold: None, a float or a per-ray array.

        Returns:
            The threshold to use, same kind as ``eps`` (a float for None).
        """
        floor = _ROOT_TOL_FACTOR * as_float(getattr(self.geometry, "tol", 0.0))
        if eps is None:
            return max(1e-9, floor)
        if isinstance(eps, int | float):
            return max(float(eps), floor)
        return be.maximum(eps, be.full_like(eps, floor))

    def _distance(self, rays: RealRays) -> Any:
        """Call the wrapped ``distance``, passing the aperture if it takes one."""
        if self._takes_aperture:
            return self.geometry.distance(
                rays, aperture=_DiskAperture(self.aperture_radius)
            )
        return self.geometry.distance(rays)

    def _distance_or_nan(self, rays: RealRays) -> Any:
        """Distance per ray, NaN for rays the geometry refuses to evaluate.

        Some geometries raise instead of returning NaN when a ray's iterate
        leaves their normalized domain (``ZernikePolynomialGeometry``). Such
        a ray cannot hit the face, so it is a miss. The batch is split until
        the offending rays are isolated; a batch that evaluates is untouched.
        """
        try:
            return self._distance(rays)
        except ValueError:
            n = int(rays.x.shape[0])
            if n == 1:
                return be.full_like(rays.x, be.nan)
            h = n // 2
            return be.concatenate(
                [
                    self._distance_or_nan(_slice_rays(rays, slice(0, h))),
                    self._distance_or_nan(_slice_rays(rays, slice(h, n))),
                ]
            )

    def _z_slab(self) -> tuple[float, float]:
        """Padded range of the face's sag over the aperture, as detached floats."""
        sag = self._sag_samples(_BBOX_GRID)
        lo, hi = float(np.nanmin(sag)), float(np.nanmax(sag))
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return -math.inf, math.inf
        pad = _SLAB_PAD * (hi - lo) + 1e-6 * max(as_float(self.aperture_radius), 1.0)
        return lo - pad, hi + pad

    def _candidates(self, origins: Any, directions: Any) -> np.ndarray:
        """Boolean mask of rays whose line can reach the face.

        A hit lies on the face, so its ``z`` is inside the sag slab and its
        radius is inside the aperture. A ray qualifies when, over the part of
        its line (``t >= 0``) inside the slab, it comes within the aperture
        radius of the z-axis. This is exact for the slab, never rejects a
        ray that could hit, and keeps geometries that are only defined near
        the aperture from being asked about rays that are far away.

        Args:
            origins: Origins, shape (N, 3).
            directions: Directions, shape (N, 3).

        Returns:
            Boolean NumPy mask, shape (N,).
        """
        o = np.asarray(be.to_numpy(origins), dtype=float)
        d = np.asarray(be.to_numpy(directions), dtype=float)
        zlo, zhi = self._z_slab()
        big = 1e30
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (zlo - o[:, 2]) / d[:, 2]
            tb = (zhi - o[:, 2]) / d[:, 2]
        moving = np.abs(d[:, 2]) > 1e-12
        t_lo = np.where(moving, np.minimum(ta, tb), -big)
        t_hi = np.where(moving, np.maximum(ta, tb), big)
        inside = (o[:, 2] >= zlo) & (o[:, 2] <= zhi)
        valid = np.where(moving, t_hi >= 0.0, inside)
        t_lo = np.maximum(t_lo, 0.0)
        dd = d[:, 0] ** 2 + d[:, 1] ** 2
        od = o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_star = np.where(dd > 1e-24, -od / dd, 0.0)
        t_c = np.clip(t_star, t_lo, np.maximum(t_hi, t_lo))
        cx = o[:, 0] + t_c * d[:, 0]
        cy = o[:, 1] + t_c * d[:, 1]
        r_ap = as_float(self.aperture_radius)
        return valid & (cx**2 + cy**2 <= (r_ap * (1.0 + 1e-9) + 1e-12) ** 2)

    def ray_intersect(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
        eps: float | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Intersect rays with the wrapped geometry.

        Rays whose line cannot reach the face are rejected first (see
        :meth:`_candidates`); only the rest are passed to the geometry.

        Args:
            origins: Ray origins in local frame, shape (N, 3) [mm].
            directions: Unit ray directions in local frame, shape (N, 3).
            eps: See :meth:`ComponentGeometry.ray_intersect`.

        Returns:
            ``(t, normals, hit_mask, n_geom)``. ``n_geom`` points toward local
            ``+z`` (the ``material_back`` side). Misses have ``t = inf``.
        """
        origins = be.array(origins)
        directions = be.array(directions)
        ox, oy, oz = origins[:, 0], origins[:, 1], origins[:, 2]
        dx, dy, dz = directions[:, 0], directions[:, 1], directions[:, 2]
        eps = self._accept_floor(eps)

        ones = be.ones_like(ox)
        cand = self._candidates(origins, directions)
        if cand.all():
            t = self._distance_or_nan(RealRays(ox, oy, oz, dx, dy, dz, ones, ones))
        elif cand.any():
            idx = np.nonzero(cand)[0]
            sub = RealRays(
                ox[idx],
                oy[idx],
                oz[idx],
                dx[idx],
                dy[idx],
                dz[idx],
                ones[idx],
                ones[idx],
            )
            t = _scatter(self._distance_or_nan(sub), cand, ox)
        else:
            t = be.full_like(ox, be.nan)

        finite = be.isfinite(t)
        t_safe = be.where(finite, t, be.zeros_like(t))
        px = ox + t_safe * dx
        py = oy + t_safe * dy
        pz = oz + t_safe * dz
        in_aperture = (px**2 + py**2) <= self.aperture_radius**2
        hit_mask = finite & (t > eps) & in_aperture

        inf_arr = be.ones_like(t) * be.inf
        t_out = be.where(hit_mask, t_safe, inf_arr)

        # Normals from finite points only: a NaN lane would poison gradients.
        px = be.where(hit_mask, px, be.zeros_like(px))
        py = be.where(hit_mask, py, be.zeros_like(py))
        pz = be.where(hit_mask, pz, be.zeros_like(pz))
        nx, ny, nz = self.geometry.surface_normal(
            RealRays(px, py, pz, dx, dy, dz, ones, ones)
        )
        n_raw = be.stack([nx, ny, nz], axis=1)
        # Sequential geometries disagree on the sign of the normal (the conic
        # family points to -z, grid sag to +z). Every face is a height
        # function, so orient n_geom toward local +z, as ConicGeometry does.
        n_raw = be.where(n_raw[:, 2:3] < 0, -n_raw, n_raw)
        n_len = (n_raw * n_raw).sum(axis=1, keepdims=True) ** 0.5
        n_geom = n_raw / (n_len + _TINY)

        dot = (directions * n_geom).sum(axis=1, keepdims=True)
        normals = be.where(dot > 0, -n_geom, n_geom)
        return t_out, normals, hit_mask, n_geom

    # ------------------------------------------------------------------
    # extents
    # ------------------------------------------------------------------

    def _sag_samples(self, n: int) -> np.ndarray:
        """Detached sag of the face on a regular grid over the aperture disk."""
        r = as_float(self.aperture_radius)
        axis = np.linspace(-r, r, n)
        gx, gy = np.meshgrid(axis, axis)
        inside = gx**2 + gy**2 <= r * r
        x = be.array(gx[inside])
        y = be.array(gy[inside])
        return np.asarray(be.to_numpy(self.geometry.sag(x, y)), dtype=float)

    def rim_sag(self, n_samples: int = _RIM_SAMPLES) -> float:
        """Mean sag on the aperture ring [mm].

        A freeform face is not axisymmetric, so its rim is not planar. The
        lens edge is a cylindrical frustum, which can only meet the face at
        one height; this mean is that height. The sag on the ring may differ
        from it by the non-axisymmetric part of the rim.

        Args:
            n_samples: Points on the ring.

        Returns:
            The mean ring sag, as a detached float.
        """
        r = as_float(self.aperture_radius)
        theta = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
        x = be.array(r * np.cos(theta))
        y = be.array(r * np.sin(theta))
        z = np.asarray(be.to_numpy(self.geometry.sag(x, y)), dtype=float)
        return float(z.mean())

    def bounding_box(self, transform: tuple[np.ndarray, np.ndarray]) -> AABB:
        """Return the AABB in global coordinates.

        The sag range is sampled on a grid over the aperture disk and padded
        by 2 percent.

        Args:
            transform: ``(translation, rotation_matrix)``, local -> global.

        Returns:
            AABB in the global frame.
        """
        t_vec = np.array(transform[0], dtype=float)
        rot = np.array(transform[1], dtype=float)
        r = as_float(self.aperture_radius)
        sag = self._sag_samples(_BBOX_GRID)
        lo, hi = float(np.nanmin(sag)), float(np.nanmax(sag))
        if not (math.isfinite(lo) and math.isfinite(hi)):
            lo, hi = 0.0, 0.0
        pad = _BBOX_PAD * (hi - lo) + 1e-9
        z_min, z_max = min(lo, 0.0) - pad, max(hi, 0.0) + pad
        corners_local = np.array(
            [
                [sx * r, sy * r, z]
                for sx in (-1, 1)
                for sy in (-1, 1)
                for z in (z_min, z_max)
            ],
            dtype=float,
        )
        corners_global = corners_local @ rot.T + t_vec
        return AABB(corners_global.min(axis=0), corners_global.max(axis=0))
